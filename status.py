import pandas as pd

df = pd.read_csv('sample_data/submission(1).csv')
df_filtered = df[df['is_referenced'] != 0]
print(df_filtered)