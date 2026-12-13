@echo off
REM ============================================================
REM Build firmware without opening Keil GUI.
REM Recompiles main.c only, then links with existing std-lib .o files.
REM Output: Obj\Project.hex  Obj\Project.bin  Obj\Project.axf
REM NOTE: keep this file ASCII-only (cmd uses GBK, Chinese comments break it).
REM ============================================================
setlocal
set KEIL=C:\Keil_v5\ARM\ARMCC\bin
cd /d "%~dp0"

"%KEIL%\armcc.exe" --c99 --cpu Cortex-M3 -g -O0 --apcs=interwork --split_sections -DSTM32F10X_MD -DUSE_STDPERIPH_DRIVER -I..\Libraries\CMSIS\CM3\CoreSupport -I..\Libraries\CMSIS\CM3\DeviceSupport\ST\STM32F10x -I..\Libraries\STM32F10x_StdPeriph_Driver\inc -I..\Libraries\STM32F10x_StdPeriph_Driver\src -I..\USER -c ..\USER\main.c -o Obj\main.o
if errorlevel 1 goto fail

"%KEIL%\armlink.exe" --cpu Cortex-M3 --scatter Obj\Project.sct --autoat --info summarysizes --map --list Obj\Project.map -o Obj\Project.axf --via Obj\Project.lnp
if errorlevel 1 goto fail

"%KEIL%\fromelf.exe" --i32combined --output Obj\Project.hex Obj\Project.axf
if errorlevel 1 goto fail
"%KEIL%\fromelf.exe" --bin --output Obj\Project.bin Obj\Project.axf
if errorlevel 1 goto fail

echo.
echo BUILD OK  -^> Obj\Project.hex / Obj\Project.bin
exit /b 0

:fail
echo.
echo BUILD FAILED
exit /b 1
