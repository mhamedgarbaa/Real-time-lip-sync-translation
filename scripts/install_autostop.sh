#!/usr/bin/env bash
# Installs a cron job that STOPS this instance after IDLE_MINUTES with
# no SSH login and GPU utilization under 5%. Protects your AWS credit.
#   sudo bash scripts/install_autostop.sh          # install (default 30 min)
#   sudo IDLE_MINUTES=60 bash scripts/install_autostop.sh
#   sudo rm /etc/cron.d/rtdub-autostop             # disable
#
# Note: "shutdown" stops an EBS-backed EC2 instance (it isn't deleted) as long as
# the instance's shutdown behavior is "Stop", which is the default.
set -euo pipefail
IDLE_MINUTES="${IDLE_MINUTES:-30}"
CHECKS=$(( IDLE_MINUTES / 5 ))

cat > /usr/local/bin/rtdub-idle-check <<EOF
#!/usr/bin/env bash
STATE=/var/tmp/rtdub-idle-count
users=\$(who | wc -l)
gpu=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
gpu=\${gpu:-0}
if [ "\$users" -eq 0 ] && [ "\$gpu" -lt 5 ]; then
  n=\$(( \$(cat \$STATE 2>/dev/null || echo 0) + 1 ))
else
  n=0
fi
echo \$n > \$STATE
if [ "\$n" -ge $CHECKS ]; then
  echo 0 > \$STATE
  logger "rtdub-autostop: idle for $IDLE_MINUTES min, stopping instance"
  /sbin/shutdown -h now
fi
EOF
chmod +x /usr/local/bin/rtdub-idle-check
echo "*/5 * * * * root /usr/local/bin/rtdub-idle-check" > /etc/cron.d/rtdub-autostop
echo 0 > /var/tmp/rtdub-idle-count
echo "Auto-stop installed: instance stops after ${IDLE_MINUTES} min idle (no SSH, GPU < 5%)."
