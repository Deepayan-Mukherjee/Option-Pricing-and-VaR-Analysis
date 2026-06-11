import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LIQUID_TICKER = "ICICIBANK.NS"
ILLIQUID_TICKER = "NESTLEIND.NS"
LIQUID_NAME = "ICICI BANK"
ILLIQUID_NAME = "NESTLE INDIA"

rf = 0.07  # risk free rate

end_date = datetime.now()
start_date = end_date - timedelta(days=200) 


def get_stock_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    #multiindex columns fix
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df

data_liq = get_stock_data(LIQUID_TICKER, start_date, end_date)
data_illiq = get_stock_data(ILLIQUID_TICKER, start_date, end_date)


#PArt A

# calculating returns and liquidity ratio
for df in [data_liq, data_illiq]:
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['Rolling_Vol_20d'] = df['Log_Return'].rolling(20).std() * np.sqrt(252)
    df['Turnover_Value'] = df['Close'] * df['Volume']
    df['Turnover_Ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()

    # amihud
    df['Amihud'] = (df['Log_Return'].abs() / df['Turnover_Value']) * 1e9

data_liq = data_liq.dropna() 
data_illiq = data_illiq.dropna()

avg_turnover_liq = data_liq['Turnover_Value'].mean()
avg_turnover_illiq = data_illiq['Turnover_Value'].mean()
turnover_ratio = avg_turnover_liq / avg_turnover_illiq

# summary statistics table
def get_summary(df, name):
    r = df['Log_Return']
    stats = {
        'Stock': name,
        'N': str(len(r)),
        'Mean Ret (ann.)': f"{r.mean()*252:.4f}",
        'Std Dev (ann.)': f"{r.std()*np.sqrt(252):.4f}",
        'Skewness': f"{r.skew():.4f}",
        'Ex. Kurtosis': f"{r.kurtosis():.4f}",
        'Min Return': f"{r.min():.4f}",
        'Max Return': f"{r.max():.4f}",
        'Avg Roll Vol': f"{df['Rolling_Vol_20d'].mean():.4f}",
        'Avg Amihud': f"{df['Amihud'].mean():.6f}",
    }
    return stats

ss_liq = get_summary(data_liq, LIQUID_NAME)
ss_illiq = get_summary(data_illiq, ILLIQUID_NAME)
stats_df = pd.DataFrame([ss_liq, ss_illiq]).set_index('Stock').T
print(stats_df.to_string())

# correlation between vol and liquidity
corr_liq = data_liq['Rolling_Vol_20d'].corr(data_liq['Amihud'])
corr_illiq = data_illiq['Rolling_Vol_20d'].corr(data_illiq['Amihud'])
print(f"\nCorr(Vol, Amihud)  {LIQUID_NAME}: {corr_liq:.4f}   {ILLIQUID_NAME}: {corr_illiq:.4f}")

# Part A plots
fig, axes = plt.subplots(3, 2, figsize=(14, 12))
fig.suptitle('Part A: Volatility & Liquidity Analysis', fontsize=14, fontweight='bold')

for idx, (df, nm) in enumerate([(data_liq, LIQUID_NAME), (data_illiq, ILLIQUID_NAME)]):
    
    axes[0][idx].plot(df.index, df['Rolling_Vol_20d'], color='#1a5276', lw=1)
    axes[0][idx].set_title(f'{nm} - 20d Rolling Vol (Annualized)')
    axes[0][idx].set_ylabel('Volatility')
    axes[0][idx].grid(True, alpha=0.3)
    axes[0][idx].tick_params(axis='x', rotation=30)

    axes[1][idx].plot(df.index, df['Amihud'], color='#c0392b', lw=1)
    axes[1][idx].set_title(f'{nm} - Amihud Illiquidity')
    axes[1][idx].set_ylabel('Illiquidity')
    axes[1][idx].grid(True, alpha=0.3)
    axes[1][idx].tick_params(axis='x', rotation=30)

    c = df['Rolling_Vol_20d'].corr(df['Amihud'])
    axes[2][idx].scatter(df['Rolling_Vol_20d'], df['Amihud'], alpha=0.5, s=18, color='#6c3483')
    axes[2][idx].set_title(f'{nm} - Vol vs Illiquidity (r={c:.3f})')
    axes[2][idx].set_xlabel('Rolling Vol')
    axes[2][idx].set_ylabel('Amihud')
    axes[2][idx].grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('part_a_plots.png', dpi=150, bbox_inches='tight')
plt.close()


#Part B

def black_scholes(S, K, T, r, sigma, option_type='call'):
    if T == 0 or sigma == 0:            #edge case handling
        if option_type == 'call':
            return max(S - K, 0)
        else:
            return max(K - S, 0)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if option_type == 'call':
        price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        price = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    return price

spot_liq = data_liq['Close'].iloc[-1]
spot_illiq = data_illiq['Close'].iloc[-1]
hist_vol_liq = data_liq['Log_Return'].std() * np.sqrt(252)
hist_vol_illiq = data_illiq['Log_Return'].std() * np.sqrt(252)

print(f"  {LIQUID_NAME}:  Spot={spot_liq:.2f}  HistVol={hist_vol_liq*100:.2f}%")
print(f"  {ILLIQUID_NAME}: Spot={spot_illiq:.2f}  HistVol={hist_vol_illiq*100:.2f}%")


#reading actual nse option chain data from csv
OPTION_CHAIN_FILES = {
    LIQUID_NAME: {
        '30d': {'file': 'option-chain-ED-ICICIBANK-26-May-2026.csv', 'expiry': '2026-05-26'},
        '60d': {'file': 'option-chain-ED-ICICIBANK-30-Jun-2026.csv', 'expiry': '2026-06-30'},
    },
    ILLIQUID_NAME: {
        '30d': {'file': 'option-chain-ED-NESTLEIND-26-May-2026.csv', 'expiry': '2026-05-26'},
         # 60d expiry was not available for illiquid stock. This implies dryer markets
    },
}

def clean_nse_number(x):

    if isinstance(x, str):
        x = x.replace(',', '').strip()
        if x == '-' or x == '':
            return float('nan')
        return float(x)
    return x

def read_option_chain(csv_path):
   #reading option chain csv and cleaning the file for analysis
    df = pd.read_csv(csv_path, header=1)
    chain = pd.DataFrame({
        'Strike': df['STRIKE'].apply(clean_nse_number),
        'Call_LTP': df['LTP'].apply(clean_nse_number),
        'Call_IV': df['IV'].apply(clean_nse_number),
        'Call_Volume': df['VOLUME'].apply(clean_nse_number),
        'Put_LTP': df['LTP.1'].apply(clean_nse_number),
        'Put_IV': df['IV.1'].apply(clean_nse_number),
        'Put_Volume': df['VOLUME.1'].apply(clean_nse_number),
    })
    chain = chain.dropna(subset=['Strike'])
    return chain

def find_best_strike(chain, target_strike, option_type):
    col = 'Call_LTP' if option_type == 'call' else 'Put_LTP'
    valid = chain.dropna(subset=[col])
    if len(valid) == 0:
        return None, float('nan'), float('nan')
    idx = (valid['Strike'] - target_strike).abs().idxmin()
    row = valid.loc[idx]
    iv_col = 'Call_IV' if option_type == 'call' else 'Put_IV'
    return int(row['Strike']), row[col], row[iv_col]


def make_option_chain_from_csv(spot, hvol, name, chain_files):
    if spot < 2000:
        si = 20
    elif spot < 10000:
        si = 50
    else:
        si = 100

    atm_target = round(spot / si) * si
    otm_call_target = round(spot * 1.075 / si) * si #snaps strike to strike interval
    otm_put_target = round(spot * 0.925 / si) * si

    options = []


    for mat_label in ['30d', '60d']:
        if mat_label not in chain_files:
            continue

        csv_info = chain_files[mat_label]
        T = (datetime.strptime(csv_info['expiry'], '%Y-%m-%d') - datetime.now()).days / 365 #calculates time to expiry in years
        chain = read_option_chain(csv_info['file'])

        for target_k, otype, label in [(atm_target, 'call', 'ATM Call'),
                                        (otm_call_target, 'call', 'OTM Call'),     #loops between the three option types  and calculates the parameteres needed
                                        (otm_put_target, 'put', 'OTM Put')]:
            actual_k, mkt_price, mkt_iv = find_best_strike(chain, target_k, otype)
            if actual_k is None:
                continue
            bsm_px = black_scholes(spot, actual_k, T, rf, hvol, otype)
            deviation = (mkt_price - bsm_px) / bsm_px * 100
            moneyness = (actual_k - spot) / spot * 100

            options.append({
                'Stock': name, 'Mat': mat_label, 'Type': label,
                'Opt': otype.upper(), 'Spot': round(spot, 2),
                'Strike': actual_k, 'T': round(T, 4),
                'Expiry': csv_info['expiry'],
                'HistVol': round(hvol, 4),                                #appends option parameteres as a dictionary 
                'BSM': round(bsm_px, 2),
                'MktPrice': round(mkt_price, 2),
                'MktIV': round(mkt_iv, 2) if not np.isnan(mkt_iv) else '-',
                'DevPct': round(deviation, 2),
                'Moneyness': round(moneyness, 1),
            })

    return options
opts_liq = make_option_chain_from_csv(spot_liq, hist_vol_liq, LIQUID_NAME, OPTION_CHAIN_FILES[LIQUID_NAME])
opts_illiq = make_option_chain_from_csv(spot_illiq, hist_vol_illiq, ILLIQUID_NAME, OPTION_CHAIN_FILES[ILLIQUID_NAME])
all_opts = opts_liq + opts_illiq
opts_df = pd.DataFrame(all_opts)


print("\n" + opts_df[['Stock','Mat','Type','Spot','Strike','Expiry','HistVol','BSM','MktPrice','MktIV','DevPct']].to_string(index=False))



#Part C
def compute_greeks(S, K, T, r, sig, option_type='call'):

    '''if T == 0 or sig == 0:
        if option_type == 'call':
            return {'Delta': 1, 'Gamma': 0, 'Vega': 0}
        else:
            return {'Delta': -1, 'Gamma': 0, 'Vega': 0}
'''

    d1 = (np.log(S/K) + (r + 0.5*sig**2)*T) / (sig*np.sqrt(T))

    if option_type == 'call':
        delta = norm.cdf(d1)
    else:
        delta = norm.cdf(d1) - 1

    gamma = norm.pdf(d1) / (S * sig * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100  # per 1% vol move

    return {'Delta': round(delta, 4), 'Gamma': round(gamma, 6), 'Vega': round(vega, 2)}

# computing greeks for all options
greeks_list = []
for o in all_opts:
    g = compute_greeks(o['Spot'], o['Strike'], o['T'], rf, o['HistVol'], o['Opt'].lower())
    row = {'Stock': o['Stock'], 'Mat': o['Mat'], 'Type': o['Type'],
           'Strike': o['Strike'], 'BSM': o['BSM']}
    row.update(g)
    greeks_list.append(row)

greeks_df = pd.DataFrame(greeks_list)
print("\n" + greeks_df.to_string(index=False))

# portfolio analysis function
def do_portfolio_analysis(opts, name, spot, hvol):
    T = 30/365
    sig = hvol

    # find the ATM call and OTM put (30d maturity)
    atm = None
    otp = None
    for o in opts:
        if o['Mat'] == '30d' and 'ATM' in o['Type']:
            atm = o
        if o['Mat'] == '30d' and 'OTM Put' in o['Type']:
            otp = o

    positions = [
        {'label': 'ATM Call', 'qty': 1, 'K': atm['Strike'], 'type': 'call', 'price': atm['BSM']},
        {'label': 'OTM Put',  'qty': 1, 'K': otp['Strike'], 'type': 'put',  'price': otp['BSM']},
    ]

    # portfolio greeks
    port_delta = 0
    port_gamma = 0
    port_vega = 0
    total_cost = 0
    for p in positions:
        g = compute_greeks(spot, p['K'], T, rf, sig, p['type'])
        port_delta += g['Delta']
        port_gamma += g['Gamma']
        port_vega += g['Vega']
        total_cost += p['price']

    # delta hedge
    hedge_shares = round(-port_delta, 4)

    
    # scenario analysis across price change and volatility shocks
    scenarios = [
        ('Price -2%', -0.02, 0),
        ('Price -1%', -0.01, 0),
        ('Price +1%', 0.01, 0),
        ('Price +2%', 0.02, 0),
        ('Vol -20%', 0, -0.2),
        ('Vol +20%', 0, 0.2),
    ]

    # Calculates how profit and losses vary for hedged vs unhedged portfolios
    scen_results = []
    for label, dp, dv in scenarios:
        new_spot = spot * (1 + dp)
        new_vol = sig * (1 + dv)
        opt_pnl = 0
        for p in positions:
            new_price = black_scholes(new_spot, p['K'], T, rf, new_vol, p['type'])
            opt_pnl += (new_price - p['price'])
        hedge_pnl = hedge_shares * (new_spot - spot)
        scen_results.append({
            'Scenario': label,
            'OptPnL': round(opt_pnl, 2),
            'HedgePnL': round(hedge_pnl, 2),
            'Net': round(opt_pnl + hedge_pnl, 2)
        })

    scen_df = pd.DataFrame(scen_results)
    print(scen_df.to_string(index=False))

    info = {
        'cost': total_cost, 'delta': port_delta, 'gamma': port_gamma,
        'vega': port_vega, 'hedge': hedge_shares,
        'atm_k': positions[0]['K'], 'put_k': positions[1]['K'],
        'atm_px': positions[0]['price'], 'put_px': positions[1]['price'],
    }
    return info, scen_df

pinfo_liq, scen_liq = do_portfolio_analysis(opts_liq, LIQUID_NAME, spot_liq, hist_vol_liq)
pinfo_illiq, scen_illiq = do_portfolio_analysis(opts_illiq, ILLIQUID_NAME, spot_illiq, hist_vol_illiq)

# Part C plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('hedged vs unhedged pnl', fontsize=13, fontweight='bold')
for i, (sc, nm) in enumerate([(scen_liq, LIQUID_NAME), (scen_illiq, ILLIQUID_NAME)]):
    x = np.arange(len(sc))
    w = 0.35
    axes[i].bar(x - w/2, sc['OptPnL'], w, label='Unhedged', color='#e74c3c', alpha=0.8)
    axes[i].bar(x + w/2, sc['Net'], w, label='Hedged', color='#27ae60', alpha=0.8)
    axes[i].set_xticks(x)
    axes[i].set_xticklabels(sc['Scenario'], rotation=35, ha='right', fontsize=8)
    axes[i].set_title(nm)
    axes[i].set_ylabel('PnL (Rs)')
    axes[i].axhline(0, color='k', lw=0.5)
    axes[i].legend(fontsize=8)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig('part_c_plots.png', dpi=150, bbox_inches='tight')
plt.close()


#Part D

def calc_var(returns, confidence_levels=[0.95, 0.99]):
    mu = returns.mean()
    sigma = returns.std()             #calculating variance
    var_dict = {}
    for cl in confidence_levels:
        var_dict[cl] = -(mu - norm.ppf(cl) * sigma)
    return var_dict, mu, sigma

def var_regime_analysis(df, name, spot):
    ret = df['Log_Return'].dropna()
    var_full, mu, sigma = calc_var(ret)

    vol_75 = df['Rolling_Vol_20d'].quantile(0.75)
    high_vol_mask = df['Rolling_Vol_20d'] >= vol_75

    normal_ret = df.loc[~high_vol_mask, 'Log_Return'].dropna()
    highvol_ret = df.loc[high_vol_mask, 'Log_Return'].dropna()

    var_normal, _, _ = calc_var(normal_ret)
    var_high, _, _ = calc_var(highvol_ret)

    rows = []
    for regime, vd, n in [('Full', var_full, len(ret)),
                           ('Normal', var_normal, len(normal_ret)),
                           ('High Vol', var_high, len(highvol_ret))]:
        rows.append({
            'Regime': regime,
            'N': n,
            'VaR95_pct': f"{vd[0.95]*100:.3f}%",
            'VaR99_pct': f"{vd[0.99]*100:.3f}%",
            'VaR95_rs': f"{vd[0.95]*spot:.2f}",
            'VaR99_rs': f"{vd[0.99]*spot:.2f}",
        })

    vdf = pd.DataFrame(rows)
    print(f"\n  {name} (Spot Rs {spot:.2f})")
    print(vdf.to_string(index=False))
    return vdf, var_full

vdf_l, vf_l = var_regime_analysis(data_liq, LIQUID_NAME, spot_liq)
vdf_i, vf_i = var_regime_analysis(data_illiq, ILLIQUID_NAME, spot_illiq)


