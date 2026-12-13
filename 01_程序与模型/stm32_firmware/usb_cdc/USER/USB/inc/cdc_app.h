/* cdc_app.h —— 应用层用到的 CDC 收发接口 */
#ifndef __CDC_APP_H
#define __CDC_APP_H

#include "stm32f10x.h"

/* 发送一串数据给主机（阻塞到发完为止） */
void CDC_Send(const uint8_t *buf, uint16_t len);

/* 从接收环形缓冲区取一个字节，没有数据返回 -1 */
int CDC_RxGetByte(void);

#endif /* __CDC_APP_H */
