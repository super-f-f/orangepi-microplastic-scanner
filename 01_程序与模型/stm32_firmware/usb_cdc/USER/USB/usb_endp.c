/* usb_endp.c —— 真实端点回调
 *
 * EP1 IN  ：设备 -> 主机 数据
 * EP3 OUT ：主机 -> 设备 数据（写进环形缓冲区，主循环取）
 */
#include "usb_lib.h"
#include "usb_conf.h"
#include "usb_prop.h"
#include "usb_desc.h"
#include "usb_pwr.h"
#include "cdc_app.h"

/* ---------------- 发送 ---------------- */
volatile uint8_t Tx_Busy = 0;

/* ---------------- 接收环形缓冲区 ---------------- */
#define RX_RING_SIZE   512

static volatile uint8_t  rx_ring[RX_RING_SIZE];
static volatile uint16_t rx_head = 0;   /* 中断里写 */
static volatile uint16_t rx_tail = 0;   /* 主循环读 */

/*******************************************************************************
* 名称 : EP1_IN_Callback
* 功能 : EP1 的一包数据发完了
*******************************************************************************/
void EP1_IN_Callback(void)
{
  Tx_Busy = 0;
}

/*******************************************************************************
* 名称 : EP3_OUT_Callback
* 功能 : 主机发来一包数据，搬进环形缓冲区
*******************************************************************************/
void EP3_OUT_Callback(void)
{
  uint8_t  tmp[VIRTUAL_COM_PORT_DATA_SIZE];
  uint16_t len;
  uint16_t i;

  len = GetEPRxCount(ENDP3);
  if (len > VIRTUAL_COM_PORT_DATA_SIZE)
  {
    len = VIRTUAL_COM_PORT_DATA_SIZE;
  }

  PMAToUserBufferCopy(tmp, ENDP3_RXADDR, len);

  for (i = 0; i < len; i++)
  {
    uint16_t next = (uint16_t)((rx_head + 1) % RX_RING_SIZE);
    if (next != rx_tail)
    {
      rx_ring[rx_head] = tmp[i];
      rx_head = next;
    }
    /* 满了就丢掉，不阻塞中断 */
  }

  /* 重新使能接收，否则只能收到第一包 */
  SetEPRxValid(ENDP3);
}

/*******************************************************************************
* 名称 : CDC_Send
* 功能 : 把 buf 里的 len 个字节发给主机（自动按 64 字节分包）
*******************************************************************************/
void CDC_Send(const uint8_t *buf, uint16_t len)
{
  uint16_t sent = 0;

  while (sent < len)
  {
    uint16_t chunk = (uint16_t)(len - sent);
    uint32_t guard;

    if (chunk > VIRTUAL_COM_PORT_DATA_SIZE)
    {
      chunk = VIRTUAL_COM_PORT_DATA_SIZE;
    }

    /* 等上一包发完（带超时，避免 USB 没连上时死等） */
    guard = 0;
    while (Tx_Busy && (guard < 20000000UL))
    {
      guard++;
    }
    if (Tx_Busy)
    {
      Tx_Busy = 0;   /* 超时，强行继续 */
    }

    Tx_Busy = 1;
    UserToPMABufferCopy((uint8_t *)(buf + sent), ENDP1_TXADDR, chunk);
    SetEPTxCount(ENDP1, chunk);
    SetEPTxValid(ENDP1);

    sent = (uint16_t)(sent + chunk);
  }

  /* 等最后一包真正发出去，避免调用者立刻改动缓冲区 */
  {
    uint32_t guard = 0;
    while (Tx_Busy && (guard < 20000000UL))
    {
      guard++;
    }
    Tx_Busy = 0;
  }
}

/*******************************************************************************
* 名称 : CDC_RxGetByte
* 功能 : 从环形缓冲区取 1 字节，没有数据返回 -1
*******************************************************************************/
int CDC_RxGetByte(void)
{
  int c = -1;

  if (rx_head != rx_tail)
  {
    c = (int)rx_ring[rx_tail];
    rx_tail = (uint16_t)((rx_tail + 1) % RX_RING_SIZE);
  }

  return c;
}
