import matplotlib as mpl



def set_params_plots():
    mpl.rcParams['xtick.labelsize'] = 15
    mpl.rcParams['ytick.labelsize'] = 15 
    mpl.rcParams['axes.titlesize'] = 20
    mpl.rcParams['axes.labelsize'] = 18
    mpl.rcParams['axes.linewidth'] = 2
    mpl.rcParams['lines.linewidth'] = 2
    mpl.rcParams['lines.markersize'] = 12.5
    mpl.rcParams['legend.fontsize'] = 18
    return mpl.rcParams
    

def get_padding_title():
    padding_title = 30
    return padding_title


def get_formats():
    formats = ["pdf", "jpg", "png", "svg"]
    return formats
    
