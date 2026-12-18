import numpy as np
import pandas as pd

STATIONS = ['46059', '46022', '46014', '46013', '46026', '46028']
RAW_COLS = ['WDIR', 'WSPD_mean', 'WSPD_std', 'GST_max', 'WVHT', 'DPD', 'APD',
            'MWD', 'PRES', 'ATMP', 'WTMP', 'DEWP']
META_COLS = ['lat', 'lon', 'depth_m']


def to_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for st, g in df.groupby('station_id'):
        g = g.set_index('timestamp').sort_index()
        idx = pd.date_range(g.index.min(), g.index.max(), freq='1h', name='timestamp')
        g = g.reindex(idx)
        g['station_id'] = st
        g[META_COLS] = g[META_COLS].ffill().bfill()
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def _local_features(g: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=g.index)
    w = g['WVHT']

    # 1. Авторегрессия волны: лаги, приращения, скользящие статистики
    for k in (1, 2, 3, 6, 12, 24):
        f[f'WVHT_lag{k}'] = w.shift(k)
    for k in (1, 3, 6, 12):
        f[f'WVHT_diff{k}'] = w - w.shift(k)
    for win in (6, 12, 24):
        r = w.rolling(win, min_periods=max(2, win // 2))
        f[f'WVHT_rmean{win}'] = r.mean()
        f[f'WVHT_rmax{win}'] = r.max()
        f[f'WVHT_rstd{win}'] = r.std()
    f['WVHT_ewm6'] = w.ewm(halflife=6, ignore_na=True).mean()
    f['WVHT_ewm24'] = w.ewm(halflife=24, ignore_na=True).mean()
    
    f['WVHT_anom24'] = w - f['WVHT_rmean24']

    # 2. Период и энергия волны
    f['DPD_diff3'] = g['DPD'] - g['DPD'].shift(3)
    f['APD_diff3'] = g['APD'] - g['APD'].shift(3)
    f['steepness'] = w / (g['APD'] ** 2)          # крутизна  H / T^2
    f['energy_flux'] = w ** 2 * g['DPD']          # поток энергии  H^2 * T
    f['swell_ratio'] = g['DPD'] / g['APD']        # >> 1 — пришла зыбь

    # 3. Барическая тенденция
    for k in (3, 6, 12, 24):
        f[f'PRES_diff{k}'] = g['PRES'] - g['PRES'].shift(k)

    # 4. Ветер: векторные компоненты, разгон, накопленное воздействие
    wd = np.deg2rad(g['WDIR'])
    f['wind_u'] = -g['WSPD_mean'] * np.sin(wd)    # куда дует, восточная компонента
    f['wind_v'] = -g['WSPD_mean'] * np.cos(wd)    # северная компонента
    f['WSPD_diff3'] = g['WSPD_mean'] - g['WSPD_mean'].shift(3)
    f['WSPD_rmean6'] = g['WSPD_mean'].rolling(6, min_periods=3).mean()
    f['WSPD_rmean24'] = g['WSPD_mean'].rolling(24, min_periods=12).mean()
    f['GST_rmax6'] = g['GST_max'].rolling(6, min_periods=3).max()
    f['wind_energy6'] = (g['WSPD_mean'] ** 2).rolling(6, min_periods=3).mean()
    f['gust_factor'] = g['GST_max'] / g['WSPD_mean'].replace(0, np.nan)

    # 5. Направления -> sin/cos
    for col in ('WDIR', 'MWD'):
        rad = np.deg2rad(g[col])
        f[f'{col}_sin'] = np.sin(rad)
        f[f'{col}_cos'] = np.cos(rad)

    # 6. Неустойчивость приводного слоя (на 46026 ATMP почти нет — оставляем NaN)
    f['air_sea_dT'] = g['ATMP'] - g['WTMP']
    return f


def _network_features(grid: pd.DataFrame) -> pd.DataFrame:
    piv = grid.pivot(index='timestamp', columns='station_id', values='WVHT')
    piv = piv.reindex(pd.date_range(piv.index.min(), piv.index.max(), freq='1h'))
    piv.index.name = 'timestamp'
    dpd = grid.pivot(index='timestamp', columns='station_id', values='DPD').reindex(piv.index)
    pres = grid.pivot(index='timestamp', columns='station_id', values='PRES').reindex(piv.index)

    net = pd.DataFrame(index=piv.index)
    for st in STATIONS:
        for k in (0, 3, 6, 12):
            net[f'net_{st}_WVHT_lag{k}'] = piv[st].shift(k)
        net[f'net_{st}_WVHT_diff6'] = piv[st] - piv[st].shift(6)
    # дальний дозорный буй: период зыби и давление — ранний сигнал шторма
    net['net_46059_DPD'] = dpd['46059']
    net['net_46059_PRES_diff6'] = pres['46059'] - pres['46059'].shift(6)
    # агрегаты по работающим буям (устойчиво к ремонту отдельных станций)
    net['net_WVHT_mean'] = piv.mean(axis=1)
    net['net_WVHT_max'] = piv.max(axis=1)
    net['net_WVHT_n_alive'] = piv.notna().sum(axis=1)
    net['net_WVHT_mean_diff6'] = net['net_WVHT_mean'] - piv.shift(6).mean(axis=1)
    return net.reset_index()


G = 9.81
SWELL_SOURCES = ['46059', '46022', '46014']   # дальний океан и северные буи — откуда приходит зыбь
MAX_LAG_H = 48


def _haversine_bearing(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    dist = 2 * 6_371_000 * np.arcsin(np.sqrt(a))
    brg = np.rad2deg(np.arctan2(np.sin(dl) * np.cos(p2),
                                np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360
    return dist, brg


def _swell_propagation_features(df: pd.DataFrame, horizons=(3, 6)) -> pd.DataFrame:
    coords = df.groupby('station_id')[['lat', 'lon']].first()
    out = pd.DataFrame(index=df.index)
    t0 = df['timestamp'].min()
    pos_t = ((df['timestamp'] - t0) / pd.Timedelta(hours=1)).astype(int).to_numpy()

    for src in SWELL_SOURCES:
        s = df[df['station_id'] == src].set_index('timestamp')
        full = pd.date_range(t0, df['timestamp'].max(), freq='1h')
        w_src = s['WVHT'].reindex(full).to_numpy()
        dpd_src = s['DPD'].reindex(full).to_numpy()
        mwd_src = s['MWD'].reindex(full).to_numpy()

        dist, brg_to_src = _haversine_bearing(
            df['lat'].to_numpy(), df['lon'].to_numpy(), coords.loc[src, 'lat'], coords.loc[src, 'lon'])
        is_self = (df['station_id'] == src).to_numpy()

        T = dpd_src[pos_t]
        cg = G * T / (4 * np.pi)                      # м/с
        tau = dist / cg / 3600                        # часы
        tau[is_self] = np.nan
        out[f'swell_{src}_tau'] = tau
        # MWD — откуда идут волны; на станцию идет зыбь, пришедшая со стороны станции→источник
        out[f'swell_{src}_align'] = np.where(is_self, np.nan,
                                             np.cos(np.deg2rad(mwd_src[pos_t] - brg_to_src)))
        for H in horizons:
            lag = np.clip(np.round(tau - H), 0, MAX_LAG_H)
            idx = pos_t - np.nan_to_num(lag, nan=0).astype(int)
            val = np.where((idx >= 0) & ~np.isnan(tau), w_src[np.clip(idx, 0, None)], np.nan)
            out[f'swell_{src}_WVHT_h{H}'] = val
            # энергия, которая реально «нацелена» на станцию
            out[f'swell_{src}_WVHTalign_h{H}'] = val * np.clip(out[f'swell_{src}_align'], 0, None)
    return out


def build_features(grid: pd.DataFrame) -> pd.DataFrame:
    grid = grid.sort_values(['station_id', 'timestamp']).reset_index(drop=True)
    local = grid.groupby('station_id', group_keys=False).apply(_local_features)
    df = pd.concat([grid, local], axis=1)

    # Календарь
    df['month_sin'] = np.sin(2 * np.pi * df['timestamp'].dt.month / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['timestamp'].dt.month / 12)
    df['doy_sin'] = np.sin(2 * np.pi * df['timestamp'].dt.dayofyear / 365.25)
    df['doy_cos'] = np.cos(2 * np.pi * df['timestamp'].dt.dayofyear / 365.25)
    # суточный цикл (бриз у прибрежных буев, атмосферный прилив давления)
    df['hour_sin'] = np.sin(2 * np.pi * df['timestamp'].dt.hour / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['timestamp'].dt.hour / 24)

    df = pd.concat([df, _swell_propagation_features(df)], axis=1)

    df = df.merge(_network_features(grid), on='timestamp', how='left')
    # относительно сети: насколько эта станция выше/ниже среднего по сети
    df['WVHT_vs_net'] = df['WVHT'] - df['net_WVHT_mean']

    # Таргеты на сетке (часы, а не строки)
    g = df.groupby('station_id')['WVHT']
    df['target_wvht_3h'] = g.shift(-3)
    df['target_wvht_6h'] = g.shift(-6)
    return df


def rebuild_grid_from_processed(*splits: pd.DataFrame) -> pd.DataFrame:
    allp = pd.concat(splits, ignore_index=True)
    base = allp.drop(columns=['target_wvht_3h', 'target_wvht_6h'])
    known = pd.concat([
        allp.assign(timestamp=allp['timestamp'] + pd.Timedelta(hours=h))
            [['timestamp', 'station_id', f'target_wvht_{h}h'] + META_COLS]
            .rename(columns={f'target_wvht_{h}h': 'WVHT'})
        for h in (3, 6)
    ]).drop_duplicates(['timestamp', 'station_id'])
    extra = known.merge(base[['timestamp', 'station_id']], how='left', indicator=True)
    extra = extra[extra['_merge'] == 'left_only'].drop(columns='_merge')
    return to_hourly_grid(pd.concat([base, extra], ignore_index=True)), len(extra)
