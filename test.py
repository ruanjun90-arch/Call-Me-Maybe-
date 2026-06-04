WHITESPACE = {" ", "\t", "\n"}
DIGITS = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9'}
ALL_STRING_CHARS = set(chr(c) for c in range(32, 127)) - {'"', '\\'} - DIGITS

print(ALL_STRING_CHARS)
