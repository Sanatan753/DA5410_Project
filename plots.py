import pandas as pd
import matplotlib.pyplot as plt

# Load the combined CSV
df = pd.read_csv("combined_fruits.csv")

# Exclude Reference and Dark scans
df = df[~df["variant"].isin(["Reference", "Dark"])].copy()

# Label each row as Guava or Mango
mango_variants = ["Neelam", "Totapuri", "Totapuri-3"]
df["fruit"] = df["variant"].apply(lambda x: "Mango" if x in mango_variants else "Guava")

# 18 spectral channels in wavelength order
channels = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
wavelengths = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940]

# Average the 30 readings per subsample
cols_to_avg = {ch: "mean" for ch in channels}
cols_to_avg["brix_value"] = "first"
data = df.groupby(["fruit", "variant", "sample_id", "sub_sample_number"], as_index=False).agg(cols_to_avg)

guava = data[data["fruit"] == "Guava"]
mango = data[data["fruit"] == "Mango"]

# 1. Brix distribution for Guava and Mango
plt.figure(figsize=(8, 4))
plt.hist(guava["brix_value"], bins=15, alpha=0.6, label="Guava", color="green")
plt.hist(mango["brix_value"], bins=15, alpha=0.6, label="Mango", color="orange")
plt.title("Brix Distribution: Guava vs Mango")
plt.xlabel("Brix Value")
plt.ylabel("Count")
plt.legend()
plt.show()

# 2. Mean spectral intensity across wavelengths
plt.figure(figsize=(8, 4))
plt.plot(wavelengths, guava[channels].mean(), marker="o", label="Guava", color="green")
plt.plot(wavelengths, mango[channels].mean(), marker="o", label="Mango", color="orange")
plt.title("Average Spectral Intensity: Guava vs Mango")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Mean Intensity")
plt.legend()
plt.show()

# 3. Correlation of each channel with Brix
guava_corr = [guava[ch].corr(guava["brix_value"]) for ch in channels]
mango_corr = [mango[ch].corr(mango["brix_value"]) for ch in channels]

plt.figure(figsize=(9, 4))
plt.plot(wavelengths, guava_corr, marker="o", label="Guava", color="green")
plt.plot(wavelengths, mango_corr, marker="o", label="Mango", color="orange")
plt.axhline(0, color="black", linewidth=0.8)
plt.title("Channel Correlation with Brix")
plt.xlabel("Wavelength (nm)")
plt.ylabel("Correlation (r)")
plt.legend()
plt.show()
