import pandas as pd
# Path to your CSV file
csv_path = "Python/exploration/entsoe_NL_2021-01.csv"

#load CSV into a pandas DataFrame
df_all = pd.read_csv(csv_path)
# filter seprate dataframes for each endpoint
df_generation = df_all[df_all['endpoint'] == 'generation']
df_load = df_all[df_all['endpoint'] == 'load']


#open dataframe generation
df_generation.head()