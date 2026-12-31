#!/bin/sh
cd "$(dirname "$0")"
python3 optimize_practical.py simplified 0.05 1 practical_simplified_L0.05_s1   > log_p1.txt 2>&1
python3 optimize_practical.py simplified 0.30 1 practical_simplified_L0.3_s1    > log_p2.txt 2>&1
python3 optimize_practical.py rigorous   0.30 1 practical_rigorous_L0.3_s1      > log_p3.txt 2>&1
python3 optimize_practical.py rigorous   0.30 2 practical_rigorous_L0.3_s2      > log_p4.txt 2>&1
python3 optimize_practical.py rigorous   0.50 1 practical_rigorous_L0.5_s1      > log_p5.txt 2>&1
python3 optimize_practical.py rigorous   0.20 1 practical_rigorous_L0.2_s1      > log_p6.txt 2>&1

# T_in <= 450 C sensitivity cases (Table XII); run after the cases above
python3 optimize_practical.py simplified 0.30 1 practical_simplified_L0.3_Tin450_s1 450 > log_t1.txt 2>&1
python3 optimize_practical.py rigorous   0.30 1 practical_rigorous_L0.3_Tin450_s1   450 > log_t2.txt 2>&1
