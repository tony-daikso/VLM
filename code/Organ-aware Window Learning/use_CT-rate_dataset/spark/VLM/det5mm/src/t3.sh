cd ~/Desktop/Tony/VLM/det5mm
~/radar_env/bin/python src/s2_labels.py --ids-file lists/ids_t3.txt --out tmp_t3_light --tag t3_light --workers 3 --post-workers 2 > logs/t3_light.log 2>&1
~/radar_env/bin/python src/s2_labels.py --ids-file lists/ids_t3.txt --out tmp_t3_full --tag t3_full --full-enc --workers 3 --post-workers 2 > logs/t3_full.log 2>&1
touch logs/T3_DONE
