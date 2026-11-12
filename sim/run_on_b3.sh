#!/bin/sh
# Push RTL + bench to b3 and verify at the real array size.
# b3 has 62 GB RAM; S=128 needs >22.9 GB to verilate, which kills the local box.
set -e
tar -C "$HOME/tools" -cf - verilator-deb | ssh b3 'tar -C ~/tools -xf -'
ssh b3 'ln -sf ~/tools/verilator-deb/usr/bin/verilator_bin \
             ~/tools/verilator-deb/usr/share/verilator/bin/verilator_bin'
tar -cf - rtl sim/tb_array.cpp sim/run_verilator_tb.py | ssh b3 'tar -C ~/infchip -xf -'
ssh b3 "sed -i 's|/home/gwm/|/home/wjj/|g' ~/infchip/sim/run_verilator_tb.py"
ssh b3 'cd ~/infchip && ARRAY_S=128 python3 sim/run_verilator_tb.py'
