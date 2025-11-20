# Notebook-style script: Data loading and EDA (copy into a notebook cell)
import pandas as pd
df = pd.read_csv('data/synth.csv')
display(df.head())
print("Series count:", df['series_id'].nunique())
# basic plots (in a notebook environment)
try:
    import matplotlib.pyplot as plt
    for sid, g in df.groupby('series_id'):
        plt.plot(g['time_idx'].values[:200], g['target'].values[:200])
        break
except Exception as e:
    print('Plotting skipped:', e)