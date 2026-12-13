@echo off
chcp 65001 >nul
REM ============================================================
REM  用 pyocd + ST-Link 烧录 STM32F103C8
REM  本机 Keil 的 ST-Link 下载不稳定，用这个脚本更可靠。
REM  用法：  flash_with_pyocd.bat [hex文件路径]
REM  不填参数时默认烧录 oled_dht11_demo 的固件。
REM ============================================================
setlocal
set PACK=C:\Keil_v5\ARM\PACK\Keil\STM32F1xx_DFP\2.2.0
set HEX=%~1
if "%HEX%"=="" set HEX=%~dp0oled_dht11_demo\MDK-ARM\Obj\Project.hex

echo [1/2] 烧录 %HEX%
python -m pyocd flash --pack "%PACK%" -t stm32f103c8 --erase sector -f 1M "%HEX%"

echo [2/2] 复位并运行
python -m pyocd reset -t stm32f103rc

echo 完成。
pause
