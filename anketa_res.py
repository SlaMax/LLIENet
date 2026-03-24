import pandas as pd

file_name = 'rezultati_ankete.csv'
df = pd.read_csv(file_name)


exp_col = 'Imate li iskustva s obradom slike ili računalnim vidom?'

score_cols = [col for col in df.columns if 'Slika' in col]


df[score_cols] = df[score_cols].apply(pd.to_numeric, errors='coerce')


group_da = df[df[exp_col].str.strip().str.lower() == 'da']
group_ne = df[df[exp_col].str.strip().str.lower() == 'ne']


avg_da = group_da[score_cols].mean()
avg_ne = group_ne[score_cols].mean()


summary_df = pd.DataFrame({
    'Slika': score_cols,
    'Stručnjaci (Da)': avg_da.values,
    'Laici (Ne)': avg_ne.values,
    'Razlika': (avg_da.values - avg_ne.values)
})

print(f"Broj ispitanika sa iskustvom: {len(group_da)}")
print(f"Broj ispitanika bez iskustva: {len(group_ne)}")
print("\nUkupni prosjek (Stručnjaci):", avg_da.mean())
print("Ukupni prosjek (Laici):", avg_ne.mean())
print("\nTablica prosjeka:")
print(summary_df)
