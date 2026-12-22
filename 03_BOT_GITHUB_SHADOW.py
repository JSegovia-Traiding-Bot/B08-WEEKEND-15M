import os, json, math, time, requests
import pandas as pd
import numpy as np

ACTIVOS = ["UNIUSDT", "AVAXUSDT", "LINKUSDT", "ATOMUSDT", "SOLUSDT", "NEARUSDT", "BNBUSDT"]
REGLAS = {
    "UNIUSDT":  {"step": 0.1,  "min_q": 0.1,  "min_n": 5.0},
    "AVAXUSDT": {"step": 0.1,  "min_q": 0.1,  "min_n": 5.0},
    "LINKUSDT": {"step": 0.01, "min_q": 0.01, "min_n": 20.0},
    "ATOMUSDT": {"step": 0.1,  "min_q": 0.1,  "min_n": 5.0},
    "SOLUSDT":  {"step": 0.01, "min_q": 0.01, "min_n": 5.0},
    "NEARUSDT": {"step": 0.1,  "min_q": 0.1,  "min_n": 5.0},
    "BNBUSDT":  {"step": 0.01, "min_q": 0.01, "min_n": 5.0}
}
PROTO = "https" + ":" + "//"

def enviar_telegram(msg):
    tk = os.getenv("TELEGRAM_TOKEN", "").strip()
    cid = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if tk and cid:
        url = PROTO + "/".join(["api.telegram.org", "bot" + tk, "sendMessage"])
        for intento in range(3):
            try:
                requests.post(url, json={"chat_id": cid, "text": msg, "parse_mode": "Markdown"}, timeout=15)
                break
            except Exception as e:
                print(f"Error Telegram (intento {intent + 1}):", e)
                time.sleep(2)

def cargar_estado():
    if os.path.exists("estado_bot.json"):
        try:
            with open("estado_bot.json", "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"balance": 60.00, "ultimas_velas": {}, "posiciones": {}, "historial": []}

def guardar_estado(st):
    with open("estado_bot.json", "w") as f:
        json.dump(st, f, indent=2)
    if st["historial"]:
        pd.DataFrame(st["historial"]).to_csv("historial_trades.csv", index=False)

def ajustar_lote(sym, qty_t, precio):
    r = REGLAS[sym]
    qty = round(math.floor(qty_t / r["step"]) * r["step"], 6)
    return qty if (qty >= r["min_q"] and (qty * precio) >= r["min_n"]) else 0.0

def descargar_vela_gate(contrato, intervalo, limite=1000):
    url_g = PROTO + "/".join(["api.gateio.ws", "api", "v4", "futures", "usdt", "candlesticks"])
    r = requests.get(url_g, params={"contract": contrato, "interval": intervalo, "limit": min(limite, 1000)}, timeout=15)
    if r.status_code == 200:
        lista = r.json()
        if lista and len(lista) > 50:
            df = pd.DataFrame(lista)[["t", "o", "h", "l", "c", "v"]].iloc[:-1].reset_index(drop=True)
            df.columns = ["ot", "o", "h", "l", "c", "v"]
            for col in ["o", "h", "l", "c", "v"]:
                df[col] = df[col].astype(float)
            df["ot"] = (df["ot"].astype(np.int64)) * 1000
            return df
    else:
        print(f"[WARN] {contrato} ({intervalo}) HTTP {r.status_code}")
    return pd.DataFrame()

def descargar_futuros_15m(sym, limite=1000):
    try:
        contrato = sym.replace("USDT", "_USDT")
        df_15m = descargar_vela_gate(contrato, "15m", limite)
        df_1h = descargar_vela_gate(contrato, "1h", 1000)
        if not df_15m.empty and not df_1h.empty and len(df_1h) >= 210:
            return preparar_datos(df_15m, df_1h)
    except Exception as e:
        print(f"[ERR] {sym}: {e}")
    return pd.DataFrame()

def preparar_datos(df, df_1h):
    df["dt"] = pd.to_datetime(df["ot"], unit="ms", utc=True)
    df["dt_vet"] = df["dt"].dt.tz_convert("Etc/GMT+4")
    df["h_key"] = df["dt"].dt.floor("1h")
    tr15 = np.maximum(df["h"]-df["l"], np.maximum(abs(df["h"]-df["c"].shift(1)), abs(df["l"]-df["c"].shift(1))))
    df["atr15"] = tr15.ewm(alpha=1/14, adjust=False).mean()
    df["vsma15"] = df["v"].rolling(20).mean()

    df_1h["dt"] = pd.to_datetime(df_1h["ot"], unit="ms", utc=True)
    d1 = df_1h.set_index("dt")[["o", "h", "l", "c"]].sort_index()
    tr1 = np.maximum(d1["h"]-d1["l"], np.maximum(abs(d1["h"]-d1["c"].shift(1)), abs(d1["l"]-d1["c"].shift(1))))
    d1["atr1"] = tr1.ewm(alpha=1/14, adjust=False).mean()
    d1["ema200"] = d1["c"].ewm(span=200, adjust=False).mean()
    fvg_d, fvg_t, fvg_b = np.zeros(len(d1), dtype=int), np.full(len(d1), np.nan), np.full(len(d1), np.nan)
    H1, L1, C1, EMA, ATR1 = d1["h"].values, d1["l"].values, d1["c"].values, d1["ema200"].values, d1["atr1"].values
    act_d, act_t, act_b, edad = 0, np.nan, np.nan, 0
    for i in range(2, len(d1)):
        if act_d != 0:
            edad += 1
            if edad > 36 or (act_d == -1 and C1[i] > act_t): act_d = 0
        if H1[i] < L1[i-2] and C1[i] < EMA[i] and (L1[i-2] - H1[i]) >= ATR1[i] * 0.4:
            act_d, act_t, act_b, edad = -1, L1[i-2], H1[i], 0
        fvg_d[i], fvg_t[i], fvg_b[i] = act_d, act_t, act_b
    d1["fvg_d"], d1["fvg_t"], d1["fvg_b"] = fvg_d, fvg_t, fvg_b
    m = df.merge(d1[["fvg_d","fvg_t","fvg_b"]].shift(1), left_on="h_key", right_index=True, how="left")
    H, L = m["h"].values, m["l"].values
    sh = (pd.Series(H).shift(2) > pd.Series(H).shift(3)) & (pd.Series(H).shift(2) > pd.Series(H).shift(4)) & \
         (pd.Series(H).shift(2) > pd.Series(H).shift(1)) & (pd.Series(H).shift(2) > pd.Series(H))
    sl = (pd.Series(L).shift(2) < pd.Series(L).shift(3)) & (pd.Series(L).shift(2) < pd.Series(L).shift(4)) & \
         (pd.Series(L).shift(2) < pd.Series(L).shift(1)) & (pd.Series(L).shift(2) < pd.Series(L))
    m["piv_h"] = pd.Series(np.where(sh, pd.Series(H).shift(2), np.nan)).ffill().values
    m["piv_l"] = pd.Series(np.where(sl, pd.Series(L).shift(2), np.nan)).ffill().values
    return m.dropna(subset=["piv_h","piv_l","atr15","vsma15","fvg_d"]).reset_index(drop=True)

def evaluar_senal_wk_hasta(df, idx_fin):
    C, H, L, ATR = df["c"].values, df["h"].values, df["l"].values, df["atr15"].values
    VOL, VSMA = df["v"].values, df["vsma15"].values
    HR, DOW = df["dt"].dt.hour.values, df["dt"].dt.dayofweek.values
    FD, FT, FB = df["fvg_d"].values, df["fvg_t"].values, df["fvg_b"].values
    PH, PL = df["piv_h"].values, df["piv_l"].values
    en_fvg_d, orden, senal_final = 0, None, None
    for i in range(5, idx_fin + 1):
        senal_final = None
        if FD[i] == -1 and H[i] >= FB[i] and C[i] <= FT[i]: en_fvg_d = -1
        elif FD[i] == 0: en_fvg_d = 0
        if orden is not None:
            elvl, slvl, ttl = orden
            if ttl <= 0 or H[i] >= slvl: orden = None
            elif H[i] >= elvl and C[i] < elvl:
                dist = abs(C[i] - slvl)
                if 0.004 <= (dist / C[i]) <= 0.025:
                    senal_final = (float(C[i]), float(slvl), float(C[i] - dist * 2.8), float(dist))
                orden = None
            else: orden = (elvl, slvl, ttl - 1)
        if orden is None and en_fvg_d == -1 and VOL[i] > VSMA[i] and (7 <= HR[i] <= 20) and (DOW[i] in {5, 6}):
            if C[i] < PL[i] and C[i-1] >= PL[i]:
                orden = (PL[i], PH[i] + ATR[i] * 0.2, 10)
    return senal_final

def ejecutar_ciclo():
    st = cargar_estado()
    for sym in ACTIVOS:
        df = descargar_futuros_15m(sym, 1000)
        if df.empty or len(df) < 50: continue
        ult_registrada = st.get("ultimas_velas", {}).get(sym, 0)
        if ult_registrada == 0:
            indices_nuevos = [len(df) - 1]
        else:
            indices_nuevos = [idx for idx in range(5, len(df)) if int(df["ot"].iloc[idx]) > ult_registrada]
        if not indices_nuevos: continue

        for idx in indices_nuevos:
            vela = df.iloc[idx]
            ult_ms = int(vela["ot"])
            h_vet = vela["dt_vet"].strftime("%Y-%m-%d %H:%M")
            h_tv = (vela["dt_vet"] + pd.Timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M")
            if sym in st["posiciones"]:
                p = st["posiciones"][sym]
                cerrar, xp, mot = False, float(vela["c"]), ""
                if vela["h"] >= p["sl"]: cerrar, xp, mot = True, p["sl"], "SL"
                elif vela["l"] <= p["tp"]: cerrar, xp, mot = True, p["tp"], "TP"
                if cerrar:
                    neto = ((p["ep"] - xp) * p["qty"]) - ((p["qty"] * p["ep"] + p["qty"] * xp) * 0.0005)
                    st["balance"] = round(st["balance"] + neto, 2)
                    st["historial"].append({"Activo": sym, "Dir": "SHORT", "Entrada": p["tin"], "Salida": h_vet, "Motivo": mot, "PyG": round(neto, 2), "Balance": st["balance"]})
                    del st["posiciones"][sym]
                    enviar_telegram(f"[CIERRE] *BOT 08-WK ({sym})*\nMotivo: `{mot}` | PyG: `${neto:+.2f}`\nBalance: `${st['balance']:.2f}` | VET: `{h_vet}`")
            sen = evaluar_senal_wk_hasta(df, idx)
            if sen is not None and sym not in st["posiciones"] and st["balance"] > 10.0:
                c, sl, tp, dist = sen
                qty = ajustar_lote(sym, min((st["balance"] * 0.0050) / dist, (st["balance"] * 10.0) / c), c)
                if qty > 0:
                    st["posiciones"][sym] = {"dir": "SHORT", "ep": c, "sl": round(sl, 4), "tp": round(tp, 4), "qty": qty, "tin": h_vet}
                    enviar_telegram(f"[ENTRADA] *BOT 08-WK - {sym}*\nLado: *SHORT* | Precio: `{c:.4f}` | SL: `{sl:.4f}` | TP: `{tp:.4f}`\nVET: `{h_vet}` | *TV: `{h_tv}`*")
            st.setdefault("ultimas_velas", {})[sym] = ult_ms
    guardar_estado(st)
    if os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch":
        enviar_telegram(f"[B08-WK Futuros] Prueba Shadow exitosa. Balance: `${st['balance']:.2f}`.")

if __name__ == "__main__":
    ejecutar_ciclo()
