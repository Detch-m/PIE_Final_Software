@echo off
cd /d "%~dp0"
set LLAMA=
if exist "%~dp0llama.cpp\llama-server.exe" set LLAMA=--llama-server "%~dp0llama.cpp\llama-server.exe"
python -m omnivoice.cli.fast_speedup --ref-audio Detch_Thai.mp3 --ref-text-file omnivoice\Transcript_Detch.md --language Thai --num-step 16 --prewarm-seconds 10 --prewarm-english-seconds 0 --translate --translate-auto --panel-port 8020 %LLAMA% %*
