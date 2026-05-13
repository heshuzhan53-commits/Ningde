#!/bin/bash
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

info()  { echo -e "${GREEN}[INFO]${NC} $1"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

if [ "$(id -u)" -ne 0 ]; then
    error "Please run as root: sudo ./deploy.sh"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "============================================================"
echo "  Comprehensive Literature Processing System - Deploy"
echo "============================================================"
echo ""

# ---- 统一的 compose 命令（自动检测 V1 / V2）----
compose() {
    if command -v docker-compose &>/dev/null; then
        docker-compose "$@"
    else
        docker compose "$@"
    fi
}

# ---- 1. Install Docker ----
install_docker() {
    if command -v docker &>/dev/null; then
        info "Docker installed: $(docker --version)"
        return
    fi

    info "Installing Docker CE (Aliyun mirror) ..."
    yum install -y yum-utils device-mapper-persistent-data lvm2
    yum-config-manager --add-repo https://mirrors.aliyun.com/docker-ce/linux/centos/docker-ce.repo
    sed -i 's+download.docker.com+mirrors.aliyun.com/docker-ce+' /etc/yum.repos.d/docker-ce.repo
    yum makecache fast
    yum install -y docker-ce docker-ce-cli containerd.io

    mkdir -p /etc/docker
    cat > /etc/docker/daemon.json << 'DAEMON'
{
  "registry-mirrors": ["https://mirror.ccs.tencentyun.com", "https://docker.mirrors.ustc.edu.cn"]
}
DAEMON

    systemctl enable docker
    systemctl start docker
    info "Docker installed: $(docker --version)"
}

# ---- 2. Load image ----
load_image() {
    if [ ! -f ningde-program.tar ]; then
        error "ningde-program.tar not found in current directory"
    fi
    info "Loading Docker image ..."
    docker load -i ningde-program.tar
    info "Image loaded"
}

# ---- 3. Prepare data dirs ----
prepare_dirs() {
    info "Creating data directories ..."
    mkdir -p data/papers data/prompts data/extraction_results
    info "Data directories ready"
}

# ---- 4. Firewall ----
open_firewall() {
    PORT=$(grep "^PORT=" .env 2>/dev/null | cut -d'=' -f2)
    PORT=${PORT:-5000}
    if command -v firewall-cmd &>/dev/null && systemctl is-active firewalld &>/dev/null; then
        info "Opening firewall port ${PORT} ..."
        firewall-cmd --permanent --add-port=${PORT}/tcp
        firewall-cmd --reload
        info "Firewall port ${PORT} opened"
    fi
}

# ---- 5. Start ----
start_service() {
    info "Starting service ..."
    compose down 2>/dev/null || true
    compose up -d

    info "Waiting for startup ..."
    sleep 5

    if compose ps | grep -q "Up\|running"; then
        echo ""
        echo "============================================================"
        echo -e "  ${GREEN}Deploy successful!${NC}"
        echo "============================================================"
        echo ""
        echo "  URL:  http://<server-ip>:5000"
        echo ""
        echo "  Commands:"
        echo "    Logs:      docker compose logs -f"
        echo "    Stop:      docker compose down"
        echo "    Restart:   docker compose restart"
        echo "    Status:    docker compose ps"
        echo ""
        echo "  Data dir:    $(pwd)/data/"
        echo "  Config:      $(pwd)/.env"
        echo "============================================================"
    else
        warn "Service may not have started. Check logs:"
        echo "  docker compose logs"
    fi
}

install_docker
load_image
prepare_dirs
open_firewall
start_service
