#!/bin/bash
# 自动检测 eth0 当前 IP，自动替换 IP 和网关
# 用法1（自动检测旧IP）：sudo ./replace_ip.sh <新IP>
# 用法2（手动指定旧IP）：sudo ./replace_ip.sh <旧IP> <新IP>
# 示例：
#   sudo bash ./replace_ip.sh 192.168.9.10
#   sudo bash ./replace_ip.sh 192.168.127.10 192.168.9.10
# 可选参数：搜索目录（默认 /etc）

set -e

# 获取当前 eth0 的 IPv4 地址
get_current_eth0_ip() {
    ip -4 addr show eth0 2>/dev/null | grep -oP '(?<=inet\s)\d+(\.\d+){3}' | head -1
}

# 根据 IP 计算网关（同网段 .1）
get_gateway_from_ip() {
    local ip="$1"
    local network="${ip%.*}"   # 取前三段
    echo "${network}.1"
}

# 参数解析
if [ $# -eq 1 ]; then
    # 自动检测旧 IP
    CURRENT_IP=$(get_current_eth0_ip)
    if [ -z "$CURRENT_IP" ]; then
        echo "错误：无法获取 eth0 的 IPv4 地址，请检查网络接口"
        exit 1
    fi
    OLD_IP="$CURRENT_IP"
    NEW_IP="$1"
    SEARCH_DIR="${2:-/etc}"
elif [ $# -eq 2 ]; then
    OLD_IP="$1"
    NEW_IP="$2"
    SEARCH_DIR="${3:-/etc}"
elif [ $# -eq 3 ]; then
    OLD_IP="$1"
    NEW_IP="$2"
    SEARCH_DIR="$3"
else
    echo "用法: $0 <新IP>                     # 自动检测 eth0 当前 IP 作为旧 IP"
    echo "       $0 <旧IP> <新IP> [搜索目录] # 手动指定旧 IP"
    exit 1
fi

# 检查 root 权限
if [ "$EUID" -ne 0 ]; then
    echo "请使用 sudo 运行此脚本"
    exit 1
fi

# 计算旧网关和新网关
OLD_GATEWAY=$(get_gateway_from_ip "$OLD_IP")
NEW_GATEWAY=$(get_gateway_from_ip "$NEW_IP")

echo "=========================================="
echo "旧 IP:   $OLD_IP"
echo "新 IP:   $NEW_IP"
echo "旧网关:  $OLD_GATEWAY"
echo "新网关:  $NEW_GATEWAY"
echo "搜索目录: $SEARCH_DIR"
echo "=========================================="

# 查找包含旧 IP 的普通文本文件（排除常见二进制/媒体扩展名）
find_files_with_ip() {
    grep -r -l -F "$1" "$SEARCH_DIR" 2>/dev/null | grep -v -E '\.(png|jpg|jpeg|gif|ico|woff|ttf|eot|pdf|doc|zip|tar|gz|so|ko|o|bin|exe|dll)$' || true
}

# 查找包含旧网关的文件（可选，但更安全地替换网关）
files_ip=$(find_files_with_ip "$OLD_IP")
files_gateway=$(find_files_with_ip "$OLD_GATEWAY")

# 合并去重
files=$(echo -e "$files_ip\n$files_gateway" | sort -u | grep -v '^$' || true)

if [ -z "$files" ]; then
    echo "未找到包含 $OLD_IP 或 $OLD_GATEWAY 的文件"
    exit 0
fi

echo "以下文件将被修改："
echo "$files"
echo

# 先备份（可选），但用户要求不备份，直接注释备份步骤
# 直接执行替换
for file in $files; do
    echo "处理: $file"
    sed -i "s/$OLD_IP/$NEW_IP/g" "$file"
    sed -i "s/$OLD_GATEWAY/$NEW_GATEWAY/g" "$file"
done

echo "替换完成。请重启相关服务或控制器使网络更改生效。"