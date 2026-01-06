#!/bin/bash

echo "[$(date +'%Y-%m-%d %H:%M:%S')] $(grep Cpus_allowed_list /proc/self/status)"
sleep 10s
echo "[$(date +'%Y-%m-%d %H:%M:%S')] Done"
