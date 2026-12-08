"""Jet substructure classification data (OpenML 42468, hls4ml_lhc_jets_hlf): 16 features, 5 classes.
Split and scaling as in the hls4ml tutorial: 80/20 with random_state 42, StandardScaler fitted on the training part."""
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

d = fetch_openml(data_id=42468, data_home="/mnt/data6/finn_plus_work/jsc/data", as_frame=False, parser="liac-arff")
x, y = d.data.astype(np.float32), LabelEncoder().fit_transform(d.target)
xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.2, random_state=42)
sc = StandardScaler().fit(xtr)
np.savez_compressed("/mnt/data6/finn_plus_work/jsc/data/jsc.npz", xtr=sc.transform(xtr).astype(np.float32), ytr=ytr.astype(np.int64),
                    xte=sc.transform(xte).astype(np.float32), yte=yte.astype(np.int64))
print("train", xtr.shape, "test", xte.shape, "classes", np.bincount(y))
