/* usb_conf.h —— CDC（虚拟串口）端点配置
 *
 * 端点分配：
 *   EP0  控制端点（USB 库内部使用）
 *   EP1  BULK IN   数据    设备 -> 主机
 *   EP2  INT  IN   通知    CDC ACM notification，8 字节
 *   EP3  BULK OUT  数据    主机 -> 设备
 *
 * 下面这些地址的单位是「2 字节」（USB 外设 PMA 的寻址单位），
 * ST 库的 UserToPMABufferCopy() 内部会做 wPMABufAddr*2，所以直接写宏名即可。
 * PMA 总容量 512 字节 = 256 个单位。本布局最大用到 0xDC+32 = 0xFC，未越界。
 */
#ifndef __USB_CONF_H
#define __USB_CONF_H

#define EP_NUM                          (4)

/* 包缓冲区描述表基地址 */
#define BTABLE_ADDRESS      (0x00)

/* EP0 */
#define ENDP0_RXADDR        (0x18)   /* 48 字节 起，64 字节 */
#define ENDP0_TXADDR        (0x58)   /* 176 字节起，64 字节 */

/* EP1  BULK IN （设备 -> 主机） */
#define ENDP1_TXADDR        (0x98)   /* 304 字节起，64 字节 */

/* EP2  INT IN （CDC 通知） */
#define ENDP2_TXADDR        (0xD8)   /* 432 字节起，8 字节 */

/* EP3  BULK OUT（主机 -> 设备） */
#define ENDP3_RXADDR        (0xDC)   /* 440 字节起，64 字节，到 504 字节，未越界 */

/* ISTR 中断事件掩码 */
#define IMR_MSK (CNTR_CTRM | CNTR_RESETM | CNTR_SUSPM | CNTR_WKUPM)

/* ---------------- 端点回调绑定 ----------------
 * 被 #define 成 NOP_Process 的端点用空回调；
 * 没有定义的那两个（EP1_IN / EP3_OUT）用 usb_endp.c 里的真实回调。
 */
/* EP1_IN_Callback  —— 真实回调，不要定义 */
#define  EP2_IN_Callback   NOP_Process
#define  EP3_IN_Callback   NOP_Process
#define  EP4_IN_Callback   NOP_Process
#define  EP5_IN_Callback   NOP_Process
#define  EP6_IN_Callback   NOP_Process
#define  EP7_IN_Callback   NOP_Process

#define  EP1_OUT_Callback   NOP_Process
#define  EP2_OUT_Callback   NOP_Process
/* EP3_OUT_Callback —— 真实回调，不要定义 */
#define  EP4_OUT_Callback   NOP_Process
#define  EP5_OUT_Callback   NOP_Process
#define  EP6_OUT_Callback   NOP_Process
#define  EP7_OUT_Callback   NOP_Process

#endif /* __USB_CONF_H */
