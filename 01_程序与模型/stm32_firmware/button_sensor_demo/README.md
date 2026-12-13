# STM32 按钮/数字传感器入门实验

工程：`MDK-ARM\Project.uvproj`

芯片：STM32F103C8T6

## 当前程序

- `PA0` 配置为内部上拉输入。
- 按钮一端接 `PA0`，另一端接 `GND`。
- 板载 LED 使用 `PC13`，低电平点亮。
- 按下按钮时 LED 亮，松开时 LED 灭。

## 下载前检查

1. Keil 打开 `MDK-ARM\Project.uvproj`。
2. 确认 Target 为 `BUTTON_SENSOR_DEMO`。
3. 编译生成 HEX。
4. 用 ST-Link 下载。
5. 按钮不要把 5V 直接接到 PA0；本实验只接地，输入使用 STM32 内部上拉。

## 推荐器件

优先使用三脚按键模块：VCC、GND、OUT。若模块输出为 3.3V 逻辑，可把 OUT 接 PA0，VCC 接 3.3V，GND 接 GND；但本程序按“按下为低电平”设计，若模块按下输出高电平，需要反转判断。
