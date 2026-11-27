#!/bin/bash
# CT-rate side: stream the files listed in pull_list_spark.txt as tar, in inode order (fewer HDD seeks)
cd /media/daikso/Tony/CT-rate/owl18/fib5/work
awk '{print "patches/"$1".npy"; print "meta/"$1".npz"}' pull_list_spark.txt | xargs ls -i | sort -n | awk '{print $2}' | tar cf - -T -
