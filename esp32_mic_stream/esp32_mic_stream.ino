/*
 * XIAO ESP32S3 + INMP441 (mic) + Adafruit TLV320DAC3100 (speaker)
 *      <->  WiFi (UDP)  <->  laptop
 *
 * MIC:     streams 16-bit mono PCM from an INMP441 to the laptop over UDP.
 * SPEAKER: receives 16-bit mono PCM over UDP (port SPK_UDP_PORT) and plays it
 *          through the TLV320DAC3100's class-D speaker amplifier.
 *
 * The mic and the DAC SHARE one I2S bus (same BCLK and WS), so this uses one
 * full-duplex I2S port: TX -> DAC, RX <- mic. The ESP32 is the I2S master.
 * The DAC has no MCLK; it makes its clock from BCLK with its internal PLL, so
 * it must be configured over I2C after the I2S clocks are running.
 *
 * Board:    Tools > Board > esp32 > "XIAO_ESP32S3"
 *           Tools > USB CDC On Boot > "Enabled"  (otherwise Serial uses
 *           GPIO43/44 and collides with the mic data pin on GPIO44)
 * Core:     "esp32 by Espressif Systems" v3.x (ESP-IDF 5 I2S driver)
 *
 * ---------------------------------------------------------------------------
 * WIRING (from the schematic)
 *
 *   XIAO ESP32S3        INMP441         TLV320DAC3100 breakout
 *   D8  GPIO7  BITCLK   SCK             BCK
 *   D9  GPIO8  WRDSLCT  WS              WSEL
 *   D10 GPIO9  DIGAUDOUT                DIN
 *   D7  GPIO44 MICIN    SD
 *   D4  GPIO5  COM1                     SDA
 *   D5  GPIO6  COM2                     SCL
 *   D0  GPIO1  RST                      RST
 *   3V3                 VDD
 *   GND                 GND, L/R        GND
 *   5V (PowerBoost)                     VIN
 *
 *   DAC3100 MCLK, IO, HPL, HPR, AIN1, AIN2, MIC, BIAS: not connected.
 *   Speaker across SPK+ / SPK- (do not connect either side to ground).
 * ---------------------------------------------------------------------------
 *
 * How the laptop is found: see FIXED_PC_IP below. With it set, the ESP32
 * streams the mic to that address. With "", it broadcasts an "ESP32MIC" beacon
 * and the laptop replies "HELLO".
 *
 * The speaker needs no discovery: the laptop sends audio to the ESP32's IP
 * (printed on the serial monitor at boot) on port SPK_UDP_PORT.
 *
 * Debug CSV capture: send "c" over the serial port and the ESP32 records
 * CSV_CAPTURE_MS of mic audio and prints it as CSV.
 */

#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include "driver/i2s_std.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/stream_buffer.h"

// ============================ USER SETTINGS ================================

// --- Network mode ---
// 0 = join your existing WiFi network (laptop must be on the same network)
// 1 = ESP32 creates its own WiFi network; connect the laptop to it
#define USE_AP_MODE 0

const char *WIFI_SSID = "OLIN-DEVICES";      // used when USE_AP_MODE == 0
const char *WIFI_PASS = "Design&Build&Test@Olin#2026";

const char *AP_SSID = "ESP32-Mic";             // used when USE_AP_MODE == 1
const char *AP_PASS = "micstream123";          // at least 8 characters

// Laptop's IPv4 address (run "ipconfig"). Leave "" to use automatic discovery.
const char *FIXED_PC_IP = "192.168.32.129";

// WiFi transmit power. 11 dBm streamed cleanly on the old board; raise it
// (WIFI_POWER_13dBm, _15dBm, ...) only if the signal is too weak.
#define WIFI_TX_POWER WIFI_POWER_11dBm

// --- Shared I2S bus (mic + DAC) ---
#define I2S_BCLK_PIN 7     // D8  -> INMP441 SCK, DAC BCK
#define I2S_WS_PIN 8       // D9  -> INMP441 WS,  DAC WSEL
#define I2S_DOUT_PIN 9     // D10 -> DAC DIN
#define I2S_DIN_PIN 44     // D7  <- INMP441 SD

// --- DAC control (I2C) ---
#define CODEC_SDA_PIN 5    // D4
#define CODEC_SCL_PIN 6    // D5
#define CODEC_RST_PIN 1    // D0
#define CODEC_ADDR 0x18

// --- Audio ---
// The DAC's PLL numbers in codecInit() are worked out for 16000 Hz only.
#define SAMPLE_RATE 16000
#define SAMPLES_PER_PACKET 64    // 64 @ 16 kHz = 4 ms of audio per UDP packet
#define MIC_GAIN 8.0f            // digital mic gain. 16 was clipping; raise only if too quiet

// INMP441 with L/R tied to GND sends in the LEFT slot (0). If the level stays
// at 0 / -inf dB on the serial monitor, change this to 1 (right slot).
#define MIC_SLOT_OFFSET 0

// --- Speaker / DAC loudness ---
// Class-D output stage gain: 6, 12, 18 or 24 dB. This is analog gain, so it
// adds loudness without clipping the digital audio. Start at 18.
#define CLASSD_GAIN_DB 18
// DAC digital volume in dB, -63 .. +24. Digital gain clips like any digital
// gain; keep at 0 unless the audio you send is quiet.
#define DAC_DIG_VOL_DB 0
// 1 = enable the DAC's built-in dynamic range compressor (like a limiter).
#define DRC_ENABLE 0
#define DRC_ATTACK_DECAY 0xB6    // TI example value; high nibble = attack, low = decay
// Software volume applied before the DAC (clips hard above full scale).
#define SPK_GAIN 1.0f
#define SPK_PREBUFFER_MS 80      // audio queued before playback starts
#define SPK_BUFFER_BYTES (16 * 1024)   // ~0.5 s of 16 kHz audio

// I2S DMA depth. Same for mic and speaker (one call creates both). Bigger =
// survives WiFi stalls, smaller = less speaker delay.
#define I2S_DMA_MS 64

// While the speaker is playing, send silence instead of mic audio so the mic
// doesn't hear the speaker. Set to 0 to keep the mic always live.
#define MUTE_MIC_WHILE_SPEAKING 1
#define MIC_MUTE_HOLD_MS 400

// Play a 1 s 440 Hz tone after boot to prove the DAC, amp and speaker work.
#define SPK_BOOT_BEEP 1

// --- UDP ports ---
#define ESP_PORT 5006            // ESP32 listens here for HELLO
#define PC_PORT 5005             // laptop listens here for audio + beacons
#define SPK_UDP_PORT 5007        // ESP32 listens here for audio to play

#define CLIENT_TIMEOUT_MS 5000

// --- Debug CSV capture ---
#define CSV_CAPTURE_MS 1000

// ===========================================================================

static_assert(SAMPLE_RATE == 16000,
              "codecInit() PLL/divider values are for 16 kHz only; recompute them for other rates");

struct __attribute__((packed)) AudioPacket {
  char magic[4];            // "AUD0"
  uint32_t seq;             // packet counter, for loss detection on the laptop
  uint16_t sampleRate;
  uint16_t numSamples;
  int16_t samples[SAMPLES_PER_PACKET];
};

static i2s_chan_handle_t txHandle = nullptr;   // I2S TX -> DAC
static i2s_chan_handle_t rxHandle = nullptr;   // I2S RX <- mic
static bool codecOk = false;
static int32_t rawBuf[2 * SAMPLES_PER_PACKET]; // stereo frames: [L, R, L, R, ...]
static AudioPacket pkt;
static WiFiUDP udp;
static WiFiUDP spkUdp;

static StreamBufferHandle_t spkBuf = nullptr;
static uint8_t spkPkt[1500];
static volatile uint32_t lastSpeakingMs = 0;
static volatile uint32_t spkUnderruns = 0;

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
// TLV320DAC3100 control
// ---------------------------------------------------------------------------

static bool cw(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(CODEC_ADDR);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

static uint8_t cr(uint8_t reg) {
  Wire.beginTransmission(CODEC_ADDR);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)CODEC_ADDR, (uint8_t)1);
  return Wire.available() ? Wire.read() : 0xFF;
}

// Must run AFTER the I2S clocks (BCLK/WS) are running: the DAC's PLL locks to BCLK.
static bool codecInit() {
  Wire.begin(CODEC_SDA_PIN, CODEC_SCL_PIN);
  Wire.setClock(400000);

  Wire.beginTransmission(CODEC_ADDR);
  if (Wire.endTransmission() != 0) {
    Serial.printf("TLV320DAC3100 not found at 0x%02X. Check SDA=GPIO%d, SCL=GPIO%d, "
                  "power, and the RST pin.\n", CODEC_ADDR, CODEC_SDA_PIN, CODEC_SCL_PIN);
    return false;
  }

  // --- page 0: reset ---
  cw(0x00, 0x00);
  cw(0x01, 0x01);            // software reset
  delay(10);

  // --- clocks: BCLK (1.024 MHz) -> PLL -> codec ---
  // PLL_CLK = 1.024 MHz * R(2) * J(48) / P(1) = 98.304 MHz
  // DAC fs  = 98.304 MHz / (NDAC 6 * MDAC 4 * DOSR 256) = 16 kHz
  cw(0x04, 0x07);            // PLL_CLKIN = BCLK, CODEC_CLKIN = PLL
  cw(0x06, 0x30);            // J = 48
  cw(0x07, 0x00);            // D = 0 (MSB first, then LSB)
  cw(0x08, 0x00);
  cw(0x05, 0x92);            // PLL on, P = 1, R = 2
  delay(10);
  cw(0x0B, 0x86);            // NDAC = 6, powered up
  cw(0x0C, 0x84);            // MDAC = 4, powered up
  cw(0x0D, 0x01);            // DOSR = 256 (MSB)
  cw(0x0E, 0x00);            // DOSR (LSB)

  cw(0x1B, 0x30);            // I2S, 32-bit words, BCLK/WCLK are inputs (slave)
  cw(0x3C, 0x02);            // processing block PRB_P2 (stereo, with DRC)
  cw(0x74, 0x00);            // DAC volume not controlled by a pin

#if DRC_ENABLE
  // DRC filter coefficients (page 9), from the datasheet example
  cw(0x00, 0x09);
  const uint8_t hpf[] = {0x7F, 0xAB, 0x80, 0x55, 0x7F, 0x56};
  const uint8_t lpf[] = {0x00, 0x11, 0x00, 0x11, 0x7F, 0xDE};
  Wire.beginTransmission(CODEC_ADDR); Wire.write(0x0E); Wire.write(hpf, 6); Wire.endTransmission();
  Wire.beginTransmission(CODEC_ADDR); Wire.write(0x14); Wire.write(lpf, 6); Wire.endTransmission();
  cw(0x00, 0x00);
#endif

  // --- page 1: analog routing and class-D speaker driver ---
  cw(0x00, 0x01);
  cw(0x1F, 0x04);            // common mode 1.35 V (datasheet example)
  cw(0x23, 0x44);            // left DAC -> left mixer, right DAC -> right mixer
  // Class-D gain bits D4-D3: 00=6, 01=12, 10=18, 11=24 dB; D2 = 1 = not muted
  cw(0x2A, (uint8_t)((((CLASSD_GAIN_DB / 6) - 1) << 3) | 0x04));
  // The datasheet example also powers the headphone drivers. They are unconnected here.
  cw(0x1F, 0xC2);
  cw(0x20, 0x86);            // power up class-D driver
  cw(0x26, 0x80);            // route mixer to speaker, analog volume 0 dB
  delay(100);                // let the drivers settle before the DAC starts

  // --- page 0: power up the DAC, set volume, unmute ---
  cw(0x00, 0x00);
  cw(0x3F, 0xD4);            // power up left + right DAC
  const uint8_t vol = (uint8_t)(int8_t)(DAC_DIG_VOL_DB * 2);   // 0.5 dB steps
  cw(0x41, vol);
  cw(0x42, vol);
#if DRC_ENABLE
  cw(0x44, 0x7F);            // DRC on, threshold -24 dB, hysteresis 3 dB
  cw(0x45, 0x00);            // hold 0
  cw(0x46, DRC_ATTACK_DECAY);
#endif
  cw(0x40, 0x00);            // unmute DAC

  // Report class-D short-circuit flag (page 1, reg 0x20, bit 0)
  cw(0x00, 0x01);
  uint8_t cd = cr(0x20);
  cw(0x00, 0x00);
  Serial.printf("TLV320DAC3100 ready: class-D %d dB, digital %d dB, DRC %s%s\n",
                CLASSD_GAIN_DB, DAC_DIG_VOL_DB, DRC_ENABLE ? "on" : "off",
                (cd & 1) ? "  ** class-D SHORT CIRCUIT flag set: check the speaker wiring **" : "");
  return true;
}

// ---------------------------------------------------------------------------
// I2S (one full-duplex port shared by the mic and the DAC)
// ---------------------------------------------------------------------------

static void setupI2S() {
  i2s_chan_config_t chanCfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chanCfg.dma_desc_num = max(4, SAMPLE_RATE * I2S_DMA_MS / 1000 / SAMPLES_PER_PACKET);
  chanCfg.dma_frame_num = SAMPLES_PER_PACKET;
  ESP_ERROR_CHECK(i2s_new_channel(&chanCfg, &txHandle, &rxHandle));

  // Standard (Philips) I2S, 32-bit slots, stereo: 64 BCLK per frame = 1.024 MHz.
  // INMP441 sends 24 bits in the left slot; the DAC is set to 32-bit I2S words.
  i2s_std_config_t stdCfg = {
    .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
    .gpio_cfg = {
      .mclk = I2S_GPIO_UNUSED,
      .bclk = (gpio_num_t)I2S_BCLK_PIN,
      .ws = (gpio_num_t)I2S_WS_PIN,
      .dout = (gpio_num_t)I2S_DOUT_PIN,
      .din = (gpio_num_t)I2S_DIN_PIN,
      .invert_flags = {
        .mclk_inv = false,
        .bclk_inv = false,
        .ws_inv = false,
      },
    },
  };

  ESP_ERROR_CHECK(i2s_channel_init_std_mode(txHandle, &stdCfg));
  ESP_ERROR_CHECK(i2s_channel_init_std_mode(rxHandle, &stdCfg));
  ESP_ERROR_CHECK(i2s_channel_enable(txHandle));
  ESP_ERROR_CHECK(i2s_channel_enable(rxHandle));
}

static void speakerTask(void *);

static void playBootBeep() {
  int32_t st[512];                       // 256 stereo frames
  const int half = SAMPLE_RATE / 440 / 2;
  int32_t sample = 8000 << 16;
  int count = 0;
  for (int done = 0; done < SAMPLE_RATE; done += 256) {
    for (int i = 0; i < 256; i++) {
      if (count % half == 0) sample = -sample;
      count++;
      st[2 * i] = st[2 * i + 1] = sample;
    }
    size_t w = 0;
    i2s_channel_write(txHandle, st, sizeof(st), &w, portMAX_DELAY);
  }
}

static void setupSpeaker() {
  spkBuf = xStreamBufferCreate(SPK_BUFFER_BYTES, 1);
  if (!codecOk) {
    Serial.println("Speaker disabled: the DAC did not respond.");
    return;
  }
#if SPK_BOOT_BEEP
  Serial.println("Speaker test: playing a 1 s tone (no WiFi involved)");
  //playBootBeep();
#endif
  xTaskCreatePinnedToCore(speakerTask, "speaker", 4096, nullptr, 5, nullptr, 1);
}

// Pulls received audio out of the stream buffer and feeds the DAC. When there
// is no audio it writes silence; the blocking write paces the loop.
static void speakerTask(void *) {
  const size_t prebuffer = (size_t)SAMPLE_RATE * 2 * SPK_PREBUFFER_MS / 1000;
  int16_t mono[256];
  int32_t stereo[512];
  bool playing = false;

  for (;;) {
    if (!playing && xStreamBufferBytesAvailable(spkBuf) >= prebuffer) playing = true;

    int samples = 0;
    if (playing) {
      size_t n = xStreamBufferReceive(spkBuf, mono, sizeof(mono), 0);
      samples = n / 2;
      if (samples == 0) {          // ran dry: go quiet and re-buffer
        playing = false;
        spkUnderruns++;
      }
    }

    if (samples == 0) {
      memset(stereo, 0, sizeof(stereo));
      samples = 256;
    } else {
      lastSpeakingMs = millis();
      for (int i = 0; i < samples; i++) {
        float v = mono[i] * SPK_GAIN;
        if (v > 32767.0f) v = 32767.0f;
        if (v < -32768.0f) v = -32768.0f;
        int32_t s = ((int32_t)(int16_t)v) << 16;     // 16-bit sample in a 32-bit word
        stereo[2 * i] = stereo[2 * i + 1] = s;
      }
    }
    size_t w = 0;
    i2s_channel_write(txHandle, stereo, samples * 2 * sizeof(int32_t), &w, portMAX_DELAY);
  }
}

// ---------------------------------------------------------------------------
// WiFi / UDP
// ---------------------------------------------------------------------------

static void setupWiFi() {
#if USE_AP_MODE
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);
  WiFi.setTxPower(WIFI_TX_POWER);
  WiFi.setSleep(false);
  Serial.printf("Access point \"%s\" started. Connect the laptop to it.\n", AP_SSID);
  Serial.printf("ESP32 IP: %s\n", WiFi.softAPIP().toString().c_str());
#else
  WiFi.mode(WIFI_STA);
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

// Audio for the speaker: raw little-endian int16 mono at SAMPLE_RATE
static void checkSpeakerUdp() {
  while (spkUdp.parsePacket() > 0) {
    int n = spkUdp.read(spkPkt, sizeof(spkPkt));
    n &= ~1;                       // whole samples only
    if (n > 0) xStreamBufferSend(spkBuf, spkPkt, n, 0);   // dropped if the buffer is full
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

// ---------------------------------------------------------------------------
// Mic capture
// ---------------------------------------------------------------------------

// Read one packet's worth of stereo frames, keep the mic's slot, convert to int16
static void captureBlock() {
  size_t bytesRead = 0;
  i2s_channel_read(rxHandle, rawBuf, sizeof(rawBuf), &bytesRead, portMAX_DELAY);
  size_t n = bytesRead / (2 * sizeof(int32_t));    // frames

  for (size_t i = 0; i < n; i++) {
    int32_t raw = rawBuf[2 * i + MIC_SLOT_OFFSET];
    // 24-bit sample is left-justified in the 32-bit word
    float x = (float)(raw >> 8);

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

#if MUTE_MIC_WHILE_SPEAKING
  // Send silence (not nothing, so packet timing stays right) while the speaker talks
  if (lastSpeakingMs != 0 && millis() - lastSpeakingMs < MIC_MUTE_HOLD_MS) {
    memset(pkt.samples, 0, n * sizeof(int16_t));
  }
#endif

  if (csvCapturing) {
    size_t room = CSV_CAPTURE_SAMPLES - csvCount;
    size_t take = n < room ? n : room;
    for (size_t i = 0; i < take; i++) csvRaw[csvCount + i] = rawBuf[2 * i + MIC_SLOT_OFFSET];
    memcpy(csvOut + csvCount, pkt.samples, take * sizeof(int16_t));
    csvCount += take;
  }
}

static void printStats() {
  uint32_t now = millis();
  if (now - statLastMs < 2000) return;
  float db = statPeak > 0 ? 20.0f * log10f(statPeak / 32768.0f) : -INFINITY;
  Serial.printf("[%s] peak %6.1f dBFS | sent %lu pkts (%lu failed) | RSSI %d dBm | spk buf %u ms, underruns %lu | heap %lu (min %lu)\n",
                haveTarget ? "streaming" : "waiting  ", db,
                (unsigned long)statPackets, (unsigned long)statSendFails,
                WiFi.getMode() == WIFI_AP ? 0 : WiFi.RSSI(),
                (unsigned)(xStreamBufferBytesAvailable(spkBuf) * 1000 / (SAMPLE_RATE * 2)),
                (unsigned long)spkUnderruns,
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

static void dumpCsvIfDone() {
  if (!csvCapturing || csvCount < CSV_CAPTURE_SAMPLES) return;
  csvCapturing = false;

  // Serial.printf("CSV_BEGIN samples=%u rate=%d gain=%.1f streaming=%d rssi=%d\n",
  //               (unsigned)csvCount, SAMPLE_RATE, MIC_GAIN, (csvStreaming && haveTarget) ? 1 : 0,
  //               WiFi.getMode() == WIFI_AP ? 0 : WiFi.RSSI());
  // Serial.println("sample,raw32_hex,mic24,out16");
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
  delay(1000);
  Serial.println("\nXIAO ESP32S3 + INMP441 mic + TLV320DAC3100 speaker");

  // Hold the DAC in reset until the I2S clocks are running
  pinMode(CODEC_RST_PIN, OUTPUT);
  digitalWrite(CODEC_RST_PIN, LOW);

  setupWiFi();
  udp.begin(ESP_PORT);
  spkUdp.begin(SPK_UDP_PORT);
  Serial.printf("Speaker: send 16-bit mono %d Hz PCM to %s:%u\n", SAMPLE_RATE,
#if USE_AP_MODE
                WiFi.softAPIP().toString().c_str(),
#else
                WiFi.localIP().toString().c_str(),
#endif
                SPK_UDP_PORT);

  if (strlen(FIXED_PC_IP) > 0 && targetIP.fromString(FIXED_PC_IP)) {
    fixedTarget = true;
    haveTarget = true;
    targetPort = PC_PORT;
    Serial.printf("Streaming to fixed address %s:%u\n", FIXED_PC_IP, PC_PORT);
  }

  setupI2S();                              // BCLK and WS start here
  delay(20);
  digitalWrite(CODEC_RST_PIN, HIGH);       // release the DAC now that BCLK is running
  delay(20);
  codecOk = codecInit();
  setupSpeaker();

  // INMP441 needs a moment after the clock starts; discard ~300 ms
  for (int i = 0; i < (SAMPLE_RATE * 3 / 10) / SAMPLES_PER_PACKET; i++) captureBlock();

  memcpy(pkt.magic, "AUD0", 4);
  pkt.seq = 0;
  pkt.sampleRate = SAMPLE_RATE;
  statLastMs = millis();
}

void loop() {
  captureBlock();        // blocks until one packet of audio is ready; paces the loop

  checkIncoming();
  checkSpeakerUdp();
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