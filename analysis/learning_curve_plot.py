import matplotlib.pyplot as plt
import pandas as pd
import operator



def load_filtered_data(data_path, a_plus, a_minus, p_sigma, p_ncols, fr_noise):
    df = pd.read_csv(data_path, sep="\t")
    df = df.loc[df["A_plus"]==a_plus]
    df = df.loc[a_minus(df['A_minus'],0)]
    df = df.loc[df['p_sigma']==p_sigma]
    df = df.loc[df['p_ncols']==p_ncols]
    df = df.loc[df['fr_noise']==fr_noise]
    return df


def create_ABA(df):
    condition = lambda x:x > 0
    first_A = df[0:20]
    first_A = first_A[first_A["goal_x"].apply(condition)]
    first_A = first_A[first_A["goal_y"].apply(condition)]
    
    condition = lambda x:x < 0
    B = df[20:40]
    B = B[B["goal_x"].apply(condition)]
    B = B[B["goal_y"].apply(condition)]
    
    
    last_A = df[40:60]
    condition = lambda x:x > 0
    last_A = last_A[last_A["goal_x"].apply(condition)]
    last_A = last_A[last_A["goal_y"].apply(condition)]
    
    df = pd.concat([first_A, B, last_A], ignore_index=True)
    return df
 
 
def createTitle(df):
    a_minus = df['A_minus'].unique()[0]
    sigma_pc = df['p_sigma'].unique()[0]
    N_pc = df['p_ncols'].unique()[0]
    omega_nc = df['fr_noise'].unique()[0]

    group_text = f"$\sigma_{{PC}} = {sigma_pc}~$m, $N_{{PC}} = {N_pc}^2$, $\Omega_{{NC}}=${omega_nc}"

    if a_minus < 0:
        return f"Symmetric STDP\n" + group_text
    return f"Asymmetric STDP\n" + group_text


df_specs = [
    {'a_plus': 0.1, 'a_minus': operator.lt, 'p_sigma': 0.2, 'p_ncols': 21, 'fr_noise': 0},
    {'a_plus': 0.1, 'a_minus': operator.lt, 'p_sigma': 0.2, 'p_ncols': 21, 'fr_noise': 2000},
    {'a_plus': 0.1, 'a_minus': operator.gt, 'p_sigma': 0.2, 'p_ncols': 21, 'fr_noise': 0},
    {'a_plus': 0.1, 'a_minus': operator.lt, 'p_sigma': 0.04, 'p_ncols': 101, 'fr_noise': 0},
]


data = "summary_beh_dataframe.csv"
merging_columns = ['trial', 'p_ncols', 'p_sigma', 'A_plus', 'p_max_fr', 'goal_size1', 'goal_x', 'goal_y']
rows = [r'$\tau$[s]', 'DTW', 'minimum proximity']
fig, axes = plt.subplots(3, 4, figsize=(20, 15))

for i, df_spec in enumerate(df_specs):
    df = load_filtered_data(data, df_spec['a_plus'], df_spec['a_minus'], df_spec['p_sigma'], df_spec['p_ncols'], df_spec['fr_noise'])
    df = df.drop(columns=['seed'])
    df = df.groupby(merging_columns).mean()
    df = df.reset_index()
    df = create_ABA(df)
    df = df.drop(columns=['goal_size1', 'goal_x', 'goal_y'])
    
    title = createTitle(df)
    df = df.drop(columns=['A_minus', 'p_sigma', 'p_ncols', 'fr_noise'])
    
    for j, row in enumerate(rows):
        axes[j, i].set_title(title)
        axes[j, i].set_xlabel("Trials")
        axes[j, i].set_ylabel(row)
        axes[j, i].set_aspect(1)

        
    print(df)

fig.tight_layout()
fig.savefig("learning_curve.png")