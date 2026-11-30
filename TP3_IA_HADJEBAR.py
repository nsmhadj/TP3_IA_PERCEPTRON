import numpy as np
import matplotlib.pyplot as plt

# Définition des motifs A et C
motif_A = np.array([0,0,1,0,0,
                    0,1,0,1,0,
                    1,0,0,0,1,
                    1,1,1,1,1,
                    1,0,0,0,1])

motif_C = np.array([0,1,1,1,1,
                    1,0,0,0,0,
                    1,0,0,0,0,
                    1,0,0,0,0,
                    0,1,1,1,1])

# Affichage des motifs avec matplotlib
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.imshow(motif_A.reshape(5, 5), cmap='gray_r')
plt.title("Motif A")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(motif_C.reshape(5, 5), cmap='gray_r')
plt.title("Motif C")
plt.axis('off')

plt.show()

X = np.array([motif_A, motif_C]) 
Targets = np.array([[1, 0], [0, 1]])

# Fonction de Heaviside
def heaviside(v):
    return np.where(v >= 0, 1, 0)

# Calcul de la sortie du perceptron 
def calcul_sortie(x, W, theta):
    # Calcul de la somme pondérée moins le seuil
    potentiel = np.dot(x, W) - theta
    return heaviside(potentiel)
