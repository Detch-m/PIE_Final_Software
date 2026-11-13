/*
 * ESP32-WROOM-DA + INMP441  ->  WiFi (UDP)  ->  laptop
 *
 * Streams 16-bit mono PCM from an INMP441 I2S microphone to a laptop over UDP.
 * Run esp32_mic_receiver.py on the laptop to play it back live (and optionally
 * save a WAV file).
 *
 * Requires: Arduino IDE with the "esp32 by Espressif Systems" core v3.x
 *           (uses the ESP-IDF 5 I2S driver, driver/i2s_std.h).
 * Board:    Tools > Board > esp32 > "ESP32-WROOM-DA Module"
 *
 * ---------------------------------------------------------------------------
 * WIRING  (note: WS moved from D25 to D26)
 *
 *   INMP441   ESP32
 *   SD        GPIO33  (D33)   serial data
 *   SCK       GPIO32  (D32)   bit clock
 *   WS        GPIO26  (D26)   word select   <-- NOT D25 on a WROOM-DA module
 *   L/R       GND             left channel
 *   VDD       3.3V
 *   GND       GND
 *
 * Why not D25: on the ESP32-WROOM-DA, GPIO2 and GPIO25 drive the RF switch
 * that selects between the module's two PCB antennas. Using GPIO25 for I2S
 * would toggle the antenna switch 16,000 times a second and break WiFi.
 * ---------------------------------------------------------------------------
 *
 * How the laptop is found (no IP address to type in):
 *   1. ESP32 broadcasts a small "ESP32MIC" beacon once a second.
 *   2. The laptop script hears it and replies "HELLO".
 *   3. ESP32 streams audio to whoever said HELLO, as long as HELLOs keep
 *      arriving (the script sends one every second). If they stop for 5 s,
 *      the ESP32 goes back to beaconing.
 *   If your network blocks broadcasts, set FIXED_PC_IP below instead.
 *
 * Debug CSV capture: send "c" over the serial port (or run
 * esp32_csv_capture.py on the laptop) and the ESP32 records CSV_CAPTURE_MS of
 * audio while it keeps streaming, then prints it as CSV: the raw 32-bit I2S
 * word, the 24-bit mic value, and the 16-bit sample that was sent.
 */

#include <WiFi.h>
#include <WiFiUdp.h>
#include "driver/i2s_std.h"

// ============================ USER SETTINGS ================================

// --- Network mode ---
// 0 = join your existing WiFi network (laptop must be on the same network)
// 1 = ESP32 creates its own WiFi network; connect the laptop to it
#define USE_AP_MODE 0

const char *WIFI_SSID = "OLIN-DEVICES";      // used when USE_AP_MODE == 0
const char *WIFI_PASS = "Design&Build&Test@Olin#2026";

const char *AP_SSID = "ESP32-Mic";             // used when USE_AP_MODE == 1
const char *AP_PASS = "micstream123";          // at least 8 characters

// Optional: laptop's IP address, e.g. "192.168.1.50". Leave "" to use
// automatic discovery (recommended).

  // RUN THE TERMINAL
    // ipconfig
    // Use the IPv4 Address 
const char *FIXED_PC_IP = "192.168.32.53";

// WiFi transmit power. At full power (19.5 dBm) this board's sends start
// failing ~15 s into streaming and the laptop's HELLOs stop getting through;
// 11 dBm streams cleanly. Raise it (WIFI_POWER_13dBm, _15dBm, ...) only if
// the signal is too weak where the board sits.
#define WIFI_TX_POWER WIFI_POWER_11dBm

// --- Pins ---
#define I2S_SCK_PIN 32
#define I2S_WS_PIN 26
#define I2S_SD_PIN 33

// --- Audio ---
#define SAMPLE_RATE 16000        // Hz. 8000-48000 all work; 16000 is plenty for voice
#define SAMPLES_PER_PACKET 64    // 64 @ 16 kHz = 4 ms of audio per UDP packet (250 packets/s).
                                 // Smaller = less delay; each packet waits until it's full
#define MIC_GAIN 16.0f           // digital gain. Raise if too quiet, lower if it clips

// The INMP441 with L/R tied to GND transmits in the LEFT slot. If the serial
// monitor shows a level stuck at 0 (or -inf dB), change this to
// I2S_STD_SLOT_RIGHT.
#define MIC_SLOT I2S_STD_SLOT_LEFT

// --- UDP ports ---
#define ESP_PORT 5006            // ESP32 listens here for HELLO
#define PC_PORT 5005             // laptop listens here for audio + beacons

#define CLIENT_TIMEOUT_MS 5000

// --- Debug CSV capture ---
// Audio recorded per "c" command. Printing it pauses streaming: about 40 s
// per second of audio at 115200 baud.
#define CSV_CAPTURE_MS 1000

// ===========================================================================

struct __attribute__((packed)) AudioPacket {
  char magic[4];            // "AUD0"
  uint32_t seq;             // packet counter, for loss detection on the laptop
  uint16_t sampleRate;      // so the laptop never has to be told the rate
  uint16_t numSamples;
  int16_t samples[SAMPLES_PER_PACKET];
};

static i2s_chan_handle_t rxHandle = nullptr;
static int32_t rawBuf[SAMPLES_PER_PACKET];
static AudioPacket pkt;
static WiFiUDP udp;

static IPAddress targetIP;
static uint16_t targetPort = PC_PORT;
static bool haveTarget = false;
static bool fixedTarget = false;
static uint32_t lastHelloMs = 0;
static uint32_t lastBeaconMs = 0;

// DC-blocking filter state (INMP441 output has a DC offset)
static float dcPrevIn = 0.0f, dcPrevOut = 0.0f;

// Stats for the serial monitor
static uint32_t statLastMs = 0;
static uint32_t statPackets = 0, statSendFails = 0;
static int32_t statPeak = 0;

// CSV debug capture buffers, allocated only while a capture is running
#define CSV_CAPTURE_SAMPLES (SAMPLE_RATE * CSV_CAPTURE_MS / 1000)
static int32_t *csvRaw = nullptr;
static int16_t *csvOut = nullptr;
static size_t csvCount = 0;
static bool csvCapturing = false;
static bool csvStreaming = false;

// ---------------------------------------------------------------------------

static void setupI2S() {
  i2s_chan_config_t chanCfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  // One DMA buffer per packet, and enough of them to hold ~128 ms, so a WiFi
  // hiccup that stalls loop() doesn't lose audio. They only fill up during a
  // stall (loop() then catches up), so they add no delay normally.
  chanCfg.dma_desc_num = max(4, SAMPLE_RATE * 128 / 1000 / SAMPLES_PER_PACKET);
  chanCfg.dma_frame_num = SAMPLES_PER_PACKET;
  ESP_ERROR_CHECK(i2s_new_channel(&chanCfg, nullptr, &rxHandle));

  // INMP441: standard (Philips) I2S, 24-bit data in a 32-bit slot, 64 SCK per frame
  i2s_std_config_t stdCfg = {
    .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
    .gpio_cfg = {
      .mclk = I2S_GPIO_UNUSED,
      .bclk = (gpio_num_t)I2S_SCK_PIN,
      .ws = (gpio_num_t)I2S_WS_PIN,
      .dout = I2S_GPIO_UNUSED,
      .din = (gpio_num_t)I2S_SD_PIN,
      .invert_flags = {
        .mclk_inv = false,
        .bclk_inv = false,
        .ws_inv = false,
      },
    },
  };
  stdCfg.slot_cfg.slot_mask = MIC_SLOT;

  ESP_ERROR_CHECK(i2s_channel_init_std_mode(rxHandle, &stdCfg));
  ESP_ERROR_CHECK(i2s_channel_enable(rxHandle));
}

static void setupWiFi() {
#if USE_AP_MODE
  WiFi.mode(WIFI_AP);
#else
  WiFi.mode(WIFI_STA);
#endif

  // WROOM-DA: GPIO2 + GPIO25 select the antenna. Let the radio pick the
  // better one automatically.
  if (!WiFi.setDualAntennaConfig(2, 25, WIFI_RX_ANT_AUTO, WIFI_TX_ANT_AUTO)) {
    Serial.println("Warning: dual-antenna config failed");
  }

#if USE_AP_MODE
  WiFi.softAP(AP_SSID, AP_PASS);
  WiFi.setTxPower(WIFI_TX_POWER);
  WiFi.setSleep(false);
  Serial.printf("Access point \"%s\" started. Connect the laptop to it.\n", AP_SSID);
  Serial.printf("ESP32 IP: %s\n", WiFi.softAPIP().toString().c_str());
#else
  WiFi.setSleep(false);          // power-save adds 100+ ms of jitter; turn it off
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  WiFi.setTxPower(WIFI_TX_POWER);
  Serial.printf("Connecting to \"%s\"", WIFI_SSID);
  uint32_t start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print('.');
    if (millis() - start > 20000) {
      Serial.println("\nStill not connected - check WIFI_SSID / WIFI_PASS. "
                     "The ESP32 only supports 2.4 GHz networks.");
      start = millis();
    }
  }
  Serial.printf("\nConnected. ESP32 IP: %s  RSSI: %d dBm\n",
                WiFi.localIP().toString().c_str(), WiFi.RSSI());
#endif
}

static IPAddress broadcastAddress() {
#if USE_AP_MODE
  return WiFi.softAPBroadcastIP();
#else
  return WiFi.broadcastIP();
#endif
}

// Look for HELLO packets from the laptop
static void checkIncoming() {
  while (udp.parsePacket() > 0) {
    char buf[16] = {0};
    int len = udp.read((uint8_t *)buf, sizeof(buf) - 1);
    if (len >= 5 && memcmp(buf, "HELLO", 5) == 0 && !fixedTarget) {
      IPAddress from = udp.remoteIP();
      uint16_t port = udp.remotePort();
      if (!haveTarget || from != targetIP || port != targetPort) {
        Serial.printf("Laptop found at %s:%u - streaming\n", from.toString().c_str(), port);
      }
      targetIP = from;
      targetPort = port;
      haveTarget = true;
      lastHelloMs = millis();
    }
  }

  if (haveTarget && !fixedTarget && millis() - lastHelloMs > CLIENT_TIMEOUT_MS) {
    Serial.println("Laptop stopped responding - back to searching");
    haveTarget = false;
  }
}

static void sendBeaconIfNeeded() {
  if (haveTarget) return;
  if (millis() - lastBeaconMs < 1000) return;
  lastBeaconMs = millis();
  udp.beginPacket(broadcastAddress(), PC_PORT);
  udp.write((const uint8_t *)"ESP32MIC", 8);
  udp.endPacket();
  Serial.println("Waiting for laptop (run esp32_mic_receiver.py)...");
}

// Read one packet's worth of samples from the mic and convert to int16
static void captureBlock() {
  size_t bytesRead = 0;
  i2s_channel_read(rxHandle, rawBuf, sizeof(rawBuf), &bytesRead, portMAX_DELAY);
  size_t n = bytesRead / sizeof(int32_t);

  for (size_t i = 0; i < n; i++) {
    // 24-bit sample is left-justified in the 32-bit word
    float x = (float)(rawBuf[i] >> 8);

    // DC-blocking high-pass, ~13 Hz corner at 16 kHz
    float y = x - dcPrevIn + 0.995f * dcPrevOut;
    dcPrevIn = x;
    dcPrevOut = y;

    // 24-bit -> 16-bit (/256) with gain, then clip
    float s = y * (MIC_GAIN / 256.0f);
    if (s > 32767.0f) s = 32767.0f;
    if (s < -32768.0f) s = -32768.0f;
    int16_t v = (int16_t)s;
    pkt.samples[i] = v;

    int32_t a = v < 0 ? -(int32_t)v : v;
    if (a > statPeak) statPeak = a;
  }
  pkt.numSamples = (uint16_t)n;

  if (csvCapturing) {
    size_t room = CSV_CAPTURE_SAMPLES - csvCount;
    size_t take = n < room ? n : room;
    memcpy(csvRaw + csvCount, rawBuf, take * sizeof(int32_t));
    memcpy(csvOut + csvCount, pkt.samples, take * sizeof(int16_t));
    csvCount += take;
  }
}

static void printStats() {
  uint32_t now = millis();
  if (now - statLastMs < 2000) return;
  float db = statPeak > 0 ? 20.0f * log10f(statPeak / 32768.0f) : -INFINITY;
  Serial.printf("[%s] peak %6.1f dBFS | sent %lu pkts (%lu failed) | RSSI %d dBm | heap %lu (min %lu)\n",
                haveTarget ? "streaming" : "waiting  ", db,
                (unsigned long)statPackets, (unsigned long)statSendFails,
                WiFi.getMode() == WIFI_AP ? 0 : WiFi.RSSI(),
                (unsigned long)ESP.getFreeHeap(), (unsigned long)ESP.getMinFreeHeap());
  statPeak = 0;
  statPackets = 0;
  statSendFails = 0;
  statLastMs = now;
}

static void startCsvCapture() {
  csvRaw = (int32_t *)malloc(CSV_CAPTURE_SAMPLES * sizeof(int32_t));
  csvOut = (int16_t *)malloc(CSV_CAPTURE_SAMPLES * sizeof(int16_t));
  if (!csvRaw || !csvOut) {
    Serial.printf("CSV_ERROR not enough memory for %d samples (largest free block %lu bytes). "
                  "Lower CSV_CAPTURE_MS.\n",
                  CSV_CAPTURE_SAMPLES, (unsigned long)ESP.getMaxAllocHeap());
    free(csvRaw);
    free(csvOut);
    csvRaw = nullptr;
    csvOut = nullptr;
    return;
  }
  csvCount = 0;
  csvStreaming = haveTarget;
  csvCapturing = true;
  Serial.printf("Capturing %d ms of audio for CSV...\n", CSV_CAPTURE_MS);
}

// Serial command "c" starts a CSV capture
static void checkSerial() {
  while (Serial.available() > 0) {
    char c = Serial.read();
    if ((c == 'c' || c == 'C') && !csvCapturing) startCsvCapture();
  }
}

// Once the capture buffer is full, print it as CSV between CSV_BEGIN and
// CSV_END lines, then free it
static void dumpCsvIfDone() {
  if (!csvCapturing || csvCount < CSV_CAPTURE_SAMPLES) return;
  csvCapturing = false;

  Serial.printf("CSV_BEGIN samples=%u rate=%d gain=%.1f streaming=%d rssi=%d\n",
                (unsigned)csvCount, SAMPLE_RATE, MIC_GAIN, (csvStreaming && haveTarget) ? 1 : 0,
                WiFi.getMode() == WIFI_AP ? 0 : WiFi.RSSI());
  Serial.println("sample,raw32_hex,mic24,out16");
  for (size_t i = 0; i < csvCount; i++) {
    Serial.printf("%u,%08lX,%ld,%d\n", (unsigned)i, (unsigned long)(uint32_t)csvRaw[i],
                  (long)(csvRaw[i] >> 8), csvOut[i]);
  }
  Serial.println("CSV_END");

  free(csvRaw);
  free(csvOut);
  csvRaw = nullptr;
  csvOut = nullptr;
}

// ---------------------------------------------------------------------------

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\nESP32 INMP441 UDP mic streamer");

  setupWiFi();
  udp.begin(ESP_PORT);

  if (strlen(FIXED_PC_IP) > 0 && targetIP.fromString(FIXED_PC_IP)) {
    fixedTarget = true;
    haveTarget = true;
    targetPort = PC_PORT;
    Serial.printf("Streaming to fixed address %s:%u\n", FIXED_PC_IP, PC_PORT);
  }

  setupI2S();

  // INMP441 needs a moment after the clock starts; discard ~300 ms
  for (int i = 0; i < (SAMPLE_RATE * 3 / 10) / SAMPLES_PER_PACKET; i++) captureBlock();

  memcpy(pkt.magic, "AUD0", 4);
  pkt.seq = 0;
  pkt.sampleRate = SAMPLE_RATE;
  statLastMs = millis();
}

void loop() {
  captureBlock();        // blocks until 16 ms of audio is ready; paces the loop

  checkIncoming();
  checkSerial();
  sendBeaconIfNeeded();

  if (haveTarget) {
    size_t len = offsetof(AudioPacket, samples) + pkt.numSamples * sizeof(int16_t);
    udp.beginPacket(targetIP, targetPort);
    udp.write((const uint8_t *)&pkt, len);
    if (udp.endPacket()) statPackets++;
    else statSendFails++;
    pkt.seq++;
  }

  dumpCsvIfDone();
  printStats();
}
