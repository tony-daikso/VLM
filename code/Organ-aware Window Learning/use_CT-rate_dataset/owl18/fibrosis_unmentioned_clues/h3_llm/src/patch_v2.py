import sys
p, ptxt = sys.argv[1], sys.argv[2]
s = open(p).read()
a = s.index('SYSTEM = """')
b = s.index('"""', a + 12) + 3
s = s[:a] + 'PROMPT_VERSION = "v2"\nSYSTEM = open(__file__.rsplit("/", 1)[0] + "/prompt_v2.txt").read().strip()' + s[b:]
open(p, "w").write(s)
