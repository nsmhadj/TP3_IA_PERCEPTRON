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

# Apprentissage alterné de A et C
def apprentissage_alt(X, Targets, theta, mu, max_epochs):
    W = np.zeros((25, 2))
    erreurs = []
    normes_W = []

    for epoch in range(max_epochs):
        err_tot = 0

        # Présentation de A
        y_A = calcul_sortie(X[0], W, theta)
        err_A = Targets[0] - y_A
        W = W + mu * np.outer(X[0], err_A)
        err_tot = err_tot + np.sum(np.abs(err_A))

        # Présentation de C
        y_C = calcul_sortie(X[1], W, theta)
        err_C = Targets[1] - y_C
        W = W + mu * np.outer(X[1], err_C)
        err_tot = err_tot + np.sum(np.abs(err_C))

        erreurs.append(err_tot)
        normes_W.append(np.linalg.norm(W))

        if err_tot == 0:
            print(f"Convergence à l'époque {epoch}")
            break

    return W, erreurs, normes_W


# Paramètres 
theta = 1.0
mu = 0.1
max_epochs = 100

# Test sur méthodes
W_seq, err_seq, norm_seq = apprentissage_seq(X, Targets, theta, mu, max_epochs)
W_alt, err_alt, norm_alt = apprentissage_alt(X, Targets, theta, mu, max_epochs)

# Vérification de l'apprentissage
print("\n=== Vérification finale ===")
y_A_seq = calcul_sortie(X[0], W_seq, theta)
y_C_seq = calcul_sortie(X[1], W_seq, theta)
print(f"Séquentiel - A : {y_A_seq} (cible : {Targets[0]})")
print(f"Séquentiel - C : {y_C_seq} (cible : {Targets[1]})")

y_A_alt = calcul_sortie(X[0], W_alt, theta)
y_C_alt = calcul_sortie(X[1], W_alt, theta)
print(f"Alterné - A : {y_A_alt} (cible : {Targets[0]})")
print(f"Alterné - C : {y_C_alt} (cible : {Targets[1]})")

# Affichage des courbes d'erreur
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(err_seq)
plt.title("Erreur - Séquentiel")
plt.xlabel("Itérations")
plt.ylabel("Erreur")
plt.grid()

plt.subplot(1, 3, 2)
plt.plot(err_alt, 'g')
plt.title("Erreur - Alterné")
plt.xlabel("Époques")
plt.ylabel("Erreur")
plt.grid()

# Affichage de la norme des poids
plt.subplot(1, 3, 3)
plt.plot(norm_alt, color='purple')
plt.title("Norme ||W||")
plt.xlabel("Époques")
plt.ylabel("||W||")
plt.grid()

plt.tight_layout()
plt.show()