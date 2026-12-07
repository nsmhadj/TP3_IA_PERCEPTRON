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

# Apprentissage séquentiel 
def apprentissage_seq(X, Targets, theta, mu, max_epochs):
    W = np.zeros((25, 2))  # Initialisation des poids à zéro
    erreurs = []
    normes_W = []

    print("Apprentissage de A...")
    # Apprentissage de A
    for epoch in range(max_epochs):
        y = calcul_sortie(X[0], W, theta)
        erreur = Targets[0] - y

        # Mise à jour des poids
        W = W + mu * np.outer(X[0], erreur)

        err_total = np.sum(np.abs(erreur))
        erreurs.append(err_total)
        normes_W.append(np.linalg.norm(W))

        if err_total == 0:
            print(f"A appris en {epoch} époques")
            break

    print("Apprentissage de C...")
    # Apprentissage de C
    for epoch in range(max_epochs):
        y = calcul_sortie(X[1], W, theta)
        erreur = Targets[1] - y

        W = W + mu * np.outer(X[1], erreur)
        err_total = np.sum(np.abs(erreur))
        erreurs.append(err_total)
        normes_W.append(np.linalg.norm(W))

        if err_total == 0:
            print(f"C appris en {epoch} époques")
            break

    return W, erreurs, normes_W