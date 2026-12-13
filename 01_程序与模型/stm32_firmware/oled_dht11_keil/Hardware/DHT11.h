#ifndef __DHT11_H
#define __DHT11_H

#include "stm32f10x.h"

/* 最近一次读到的原始 5 字节：湿度整数/湿度小数/温度整数/温度小数/校验和 */
extern uint8_t DHT11_Raw[5];

/* 最近一次读取失败的位置：
 * 0=还没读  1/2/3=等应答信号超时（传感器没回应，多半是接线或上拉问题）
 * 4=读数据位超时  5=校验和不通过（能通信但时序/型号不对）  6=成功
 */
extern uint8_t DHT11_Stage;

void    DHT11_Init(void);
uint8_t DHT11_Read(void);      /* 成功返回 1，失败返回 0 */

#endif
