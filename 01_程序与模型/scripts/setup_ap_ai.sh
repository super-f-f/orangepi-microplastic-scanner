#!/bin/bash
# ============================================================
# setup_ap_ai.sh — Orange Pi AIpro 自建WiFi热点一键配置脚本
# ============================================================
# 运行方式: sudo bash setup_ap_ai.sh
# 
# 配置:
#   SSID:     FLY_PI
#   密码:     orangepi
#   香橙派IP: 10.66.66.66
#   网段:     10.66.66.0/24
# ============================================================

set -e

SSID="FLY_PI"
PASSWORD="orangepi"
PI_IP="10.66.66.66"
CHANNEL=6
INTERFACE="wlan0"

echo "=============================================="
echo "  Orange Pi AIpro AP 热点配置脚本"
echo "  SSID: $SSID"
echo "  IP:   $PI_IP"
echo "=============================================="

# 1. 安装必要软件
echo ""
echo "[1/4] 安装 dnsmasq..."
apt update
apt install -y dnsmasq

# 2. 停止 NetworkManager 接管 wlan0（避免冲突）
echo "[2/4] 配置 NetworkManager 不接管 wlan0..."
cat > /etc/NetworkManager/conf.d/99-ap.conf << EOF
[keyfile]
unmanaged-devices=interface-name:$INTERFACE
EOF
nmcli dev set $INTERFACE managed no 2>/dev/null || true

# 3. 配置 dnsmasq（DHCP服务器）
echo "[3/4] 配置 dnsmasq..."
mv /etc/dnsmasq.conf /etc/dnsmasq.conf.bak 2>/dev/null || true
cat > /etc/dnsmasq.conf << EOF
interface=$INTERFACE
dhcp-range=10.66.66.100,10.66.66.200,255.255.255.0,24h
dhcp-option=3,$PI_IP
dhcp-option=6,$PI_IP
EOF

# 4. 配置 wlan0 静态IP + 启动热点
echo "[4/4] 配置静态IP并启动热点..."
# 停掉可能残留的服务
systemctl stop dnsmasq 2>/dev/null || true
systemctl stop hostapd 2>/dev/null || true

# 设置 wlan0 静态IP
ip link set $INTERFACE down 2>/dev/null || true
ip addr flush dev $INTERFACE 2>/dev/null || true
ip addr add ${PI_IP}/24 dev $INTERFACE
ip link set $INTERFACE up

# 启动 dnsmasq
systemctl start dnsmasq
systemctl enable dnsmasq

# 用 nmcli 创建 AP 热点
echo ""
echo "=============================================="
echo "  正在启动 WiFi 热点..."
echo "=============================================="

nmcli con delete ap_fly 2>/dev/null || true
sleep 1

nmcli con add type wifi ifname $INTERFACE con-name ap_fly autoconnect yes ssid "$SSID"
nmcli con modify ap_fly wifi.mode ap
nmcli con modify ap_fly wifi.band bg
nmcli con modify ap_fly wifi.channel $CHANNEL
nmcli con modify ap_fly ipv4.method shared
nmcli con modify ap_fly ipv4.addresses ${PI_IP}/24
nmcli con modify ap_fly wifi-sec.key-mgmt wpa-psk
nmcli con modify ap_fly wifi-sec.psk "$PASSWORD"
nmcli con modify ap_fly connection.autoconnect yes

nmcli con up ap_fly

echo ""
echo "=============================================="
echo "  ✅ 配置完成！"
echo ""
echo "  WiFi名称:  $SSID"
echo "  WiFi密码:  $PASSWORD"
echo "  香橙派IP:  $PI_IP"
echo ""
echo "  用你的PC搜索WiFi: $SSID"
echo "  输入密码连接后，即可访问:"
echo "    SSH登录:    ssh orangepi@$PI_IP"
echo "    浏览器访问:  http://$PI_IP:8080"
echo "=============================================="