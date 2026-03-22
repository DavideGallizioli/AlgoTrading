import MetaTrader5 as mt5

path = "C:\\Program Files\\MetaTrader 5\\terminal64.exe"

ok = mt5.initialize(
    path=path,
    login=10010191010,
    password="*4XpHjRa",
    server="MetaQuotes-Demo"
)

print(f"Init: {ok}")
print(f"Last error: {mt5.last_error()}")

if ok:
    print(mt5.account_info())

mt5.shutdown()