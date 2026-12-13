/* hw_config.c —— 目标板为 STM32F103C8T6 蓝板
 *
 * 关键点：
 *   1. USB 需要精确的 48MHz 时钟。蓝板 8MHz 晶振 -> PLL x9 = 72MHz ->
 *      USBCLK = PLL/1.5 = 48MHz。这一步错，设备就枚举不出来。
 *   2. 蓝板的 USB D+ 上拉电阻（R10）是板载常接的，
 *      所以 USB_Cable_Config() 什么都不用做。
 */
#include "stm32f10x.h"
#include "hw_config.h"

/* 心跳灯：蓝板 PC13，低电平点亮 */
#define LED_GPIO        GPIOC
#define LED_PIN         GPIO_Pin_13
#define LED_RCC         RCC_APB2Periph_GPIOC

/*******************************************************************************
* 名称 : Set_System
* 功能 : 开时钟、配置心跳灯、设置中断优先级分组
*******************************************************************************/
void Set_System(void)
{
  /* 使能 GPIO 与 AFIO 时钟 */
  RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOB |
                         RCC_APB2Periph_GPIOC | RCC_APB2Periph_AFIO, ENABLE);

  LED_Init();

  /* 中断优先级分组：2 位抢占 + 2 位子优先级 */
  NVIC_PriorityGroupConfig(NVIC_PriorityGroup_2);
}

/*******************************************************************************
* 名称 : LED_Init
*******************************************************************************/
void LED_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStructure;

  RCC_APB2PeriphClockCmd(LED_RCC, ENABLE);

  GPIO_InitStructure.GPIO_Pin   = LED_PIN;
  GPIO_InitStructure.GPIO_Mode  = GPIO_Mode_Out_PP;
  GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
  GPIO_Init(LED_GPIO, &GPIO_InitStructure);

  GPIO_SetBits(LED_GPIO, LED_PIN);   /* 灭 */
}

/*******************************************************************************
* 名称 : LED_Toggle
*******************************************************************************/
void LED_Toggle(void)
{
  LED_GPIO->ODR ^= LED_PIN;
}

/*******************************************************************************
* 名称 : Set_USBClock
* 功能 : 选 USB 时钟源 = PLL/1.5，并开 USB 外设时钟
*******************************************************************************/
void Set_USBClock(void)
{
  /* USBCLK = PLLCLK / 1.5 = 72MHz / 1.5 = 48MHz */
  RCC_USBCLKConfig(RCC_USBCLKSource_PLLCLK_1Div5);

  /* 使能 USB 外设时钟 */
  RCC_APB1PeriphClockCmd(RCC_APB1Periph_USB, ENABLE);
}

/*******************************************************************************
* 名称 : USB_Interrupts_Config
*******************************************************************************/
void USB_Interrupts_Config(void)
{
  NVIC_InitTypeDef NVIC_InitStructure;

  NVIC_InitStructure.NVIC_IRQChannel = USB_LP_CAN1_RX0_IRQn;
  NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1;
  NVIC_InitStructure.NVIC_IRQChannelSubPriority = 1;
  NVIC_InitStructure.NVIC_IRQChannelCmd = ENABLE;
  NVIC_Init(&NVIC_InitStructure);
}

/*******************************************************************************
* 名称 : USB_Cable_Config
* 功能 : 某些板子需要 GPIO 控制 D+ 上拉来"插拔"USB。
*        蓝板的 1.5k 上拉是硬件常接的，这里不需要做任何事。
*        （usb_pwr.c 的 PowerOn/PowerOff 会调用它，所以必须存在。）
*******************************************************************************/
void USB_Cable_Config(FunctionalState NewState)
{
  (void)NewState;
}

/*******************************************************************************
* 名称 : Enter_LowPowerMode / Leave_LowPowerMode
* 功能 : usb_pwr.c 在挂起/唤醒时会调用它们。本项目不进低功耗，留空即可。
*******************************************************************************/
void Enter_LowPowerMode(void)
{
}

void Leave_LowPowerMode(void)
{
}

/*******************************************************************************
* 名称 : Delay_ms
* 功能 : 粗略的毫秒延时（72MHz 下的空循环，够用来闪烁和等主机）
*******************************************************************************/
void Delay_ms(uint32_t ms)
{
  volatile uint32_t i;
  while (ms--)
  {
    for (i = 0; i < 7200; i++)
    {
      __NOP();
    }
  }
}
