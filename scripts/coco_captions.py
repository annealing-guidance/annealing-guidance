import json
import sys

for a in json.load(open(sys.argv[1]))['annotations']:
    print(a['caption'].strip().replace('\n', ' '))
