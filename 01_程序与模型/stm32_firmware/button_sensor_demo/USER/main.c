/* STM32F103C8 按钮/数字传感器入门实验
 * 按钮输入：PA0（按下接地，内部上拉）
 * 板载 LED：PC13（低电平点亮）
 * 现象：按下按钮，LED 点亮；松开按钮，LED 熄灭。
 */
#include "stm32f10x.h"

#define BUTTON_PORT GPIOA
#define BUTTON_PIN  GPIO_Pin_0
#define LED_PORT    GPIOC
#define LED_PIN     GPIO_Pin_13

static void GPIO_Config(void)
{
    GPIO_InitTypeDef gpio;

    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOC, ENABLE);

    gpio.GPIO_Pin = BUTTON_PIN;
    gpio.GPIO_Mode = GPIO_Mode_IPU;
    gpio.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(BUTTON_PORT, &gpio);

    gpio.GPIO_Pin = LED_PIN;
    gpio.GPIO_Mode = GPIO_Mode_Out_PP;
    gpio.GPIO_Speed = GPIO_Speed_50MHz;
    GPIO_Init(LED_PORT, &gpio);

    GPIO_SetBits(LED_PORT, LED_PIN);       /* LED off */
}

int main(void)
{
    GPIO_Config();

    while (1)
    {
        /* 内部上拉：未按下为高电平，按下接地为低电平 */
        if (GPIO_ReadInputDataBit(BUTTON_PORT, BUTTON_PIN) == Bit_RESET)
            GPIO_ResetBits(LED_PORT, LED_PIN); /* LED on */
        else
            GPIO_SetBits(LED_PORT, LED_PIN);   /* LED off */
    }
}
