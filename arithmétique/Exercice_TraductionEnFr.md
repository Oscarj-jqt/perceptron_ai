# PROJET : TRADUCTION AUTOMATIQUE FRANÇAIS → ANGLAIS
> Architecture Seq2Seq avec Mécanisme d'Attention

## CONTEXTE ET OBJECTIFS

### Contexte

La traduction automatique est l'un des problèmes fondamentaux du traitement automatique des langues naturelles (NLP). Contrairement aux premières approches basées sur des règles linguistiques, les méthodes neuronales modernes utilisent des architectures **Sequence-to-Sequence (Seq2Seq)** qui apprennent à traduire directement à partir d'exemples.

Dans ce projet, vous allez implémenter un système de traduction français→anglais en utilisant :
- Une architecture **encodeur-décodeur** avec LSTM
- Un **mécanisme d'attention** pour gérer les dépendances longues
- La technique de **teacher forcing** pour l'entraînement

## Résolution pas à pas

### PARTIE 1 : PRÉPARATION DES DONNÉES (4 points)

#### 1.1 Acquisition du dataset

**Dataset à utiliser :** [FRA-ENG Translation Corpus](http://www.manythings.org/anki/fra-eng.zip)

Ce dataset contient environ **137,000 paires** de phrases français-anglais au format :
```
Go.	Va !
Hi.	Salut !
I won.	J'ai gagné.
```

**Tâches :**

1. Télécharger et extraire le dataset
2. Parser le fichier (format TSV : `English\tFrench\tAttribution`)
3. Créer une fonction `load_data(file_path, num_samples)` qui :
   - Charge les paires de phrases
   - Limite (éventuellement) le nombre d'exemples (pour tests rapides)
   - Normalise le texte (minuscules, suppression accents si souhaité)
   - Retourne une liste de tuples `(french_sentences, english_sentences)`

**Contraintes :**
- Commencez avec un petit subset (1000-5000 phrases) pour itérer rapidement
- Le dataset complet sera utilisé pour l'entraînement final

**Questions de réflexion :**
- Pourquoi limiter le nombre d'exemples au début ?
- Quels prétraitements sont nécessaires pour du texte ?

#### 1.2 Tokenisation et vocabulaire

**Objectif :** Convertir les phrases en séquences d'indices numériques

**Tâches :**

1. Implémenter ou utiliser un tokenizer (ex: `keras.preprocessing.text.Tokenizer`)
2. Créer deux vocabulaires séparés (français et anglais)
3. Ajouter les tokens spéciaux à chaque séquence : `<sos>` (Start Of Sequence) et `<eos>` (End Of Sequence)
4. Convertir les phrases en séquences d'indices (encodage one-hot)

**Exemple attendu :**
```python
Input:  "je mange"
Tokens: ["<sos>", "je", "mange", "<eos>"]
Indices: [1, 45, 892, 2]
```

**Contraintes :**
- Vocabulaire maximum : 10,000 mots les plus fréquents (pour limiter la complexité)
- Gérer les mots inconnus (OOV - Out Of Vocabulary)

**Questions de réflexion :**
- Pourquoi deux vocabulaires séparés ?
- À quoi servent les tokens `<sos>` et `<eos>` ?

#### 1.3 Padding et préparation pour l'entraînement

**Objectif :** Uniformiser les longueurs des séquences

**Tâches :**

1. Déterminer les longueurs maximales (`max_len_input`, `max_len_output`)
2. Appliquer le padding (complétion avec des zéros)
3. Préparer les données du décodeur avec le décalage teacher forcing :
   - **Decoder input** : `[<sos>, word1, word2, word3]` (sans le dernier mot)
   - **Decoder target** : `[word1, word2, word3, <eos>]` (sans le premier mot)

**Schéma attendu :**
```
Original:       [<sos>, "i", "eat", <eos>]
Decoder input:  [<sos>, "i", "eat"]        ← Entrée du décodeur
Decoder target: ["i", "eat", <eos>]        ← Ce qu'on veut prédire
```

**Contraintes :**
- Padding en mode 'post' (ajouter des zéros à la fin)
- Vérifier les dimensions : `(num_samples, max_len)`

**Questions de réflexion :**
- Pourquoi ce décalage entre input et target du décodeur ?
- Qu'est-ce que le "teacher forcing" ?

### PARTIE 2 : ARCHITECTURE DU MODÈLE (8 points)

#### 2.1 Encodeur (2 points)

**Objectif :** Créer l'encodeur qui lit la phrase française

**Architecture attendue :**

```
Input (indices) → Embedding → LSTM → [Outputs, State_h, State_c]
```

**Spécifications :**

- **Couche Embedding** :
  - `input_dim` = taille du vocabulaire français
  - `output_dim` = 256 (dimension des embeddings)
  - `mask_zero=True` pour ignorer le padding

- **Couche LSTM** :
  - `units` = 512 (dimension de l'espace latent)
  - `return_sequences=True` (pour l'attention)
  - `return_state=True` (pour initialiser le décodeur)

**Code squelette :**
```python
encoder_inputs = Input(shape=(None,), name='encoder_input')
enc_emb = Embedding(...)(encoder_inputs)
encoder_lstm = LSTM(..., return_sequences=True, return_state=True)
encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)
encoder_states = [state_h, state_c]
```

**Questions de réflexion :**
- Pourquoi `return_sequences=True` ?
- Que contiennent `state_h` et `state_c` ?
- Qu'est-ce que l'`embedding` ?

#### 2.2 Mécanisme d'attention (3 points)

**Objectif :** Implémenter le mécanisme d'attention dot-product

**Principe :**
À chaque timestep de génération, le décodeur "regarde" toutes les positions de l'encodeur et calcule une moyenne pondérée.

**Les 3 étapes de l'attention :**

1. **Calcul des scores** (similarité) :
   ```python
   scores = dot(decoder_output, encoder_outputs)
   # Shape: (batch, decoder_timesteps, encoder_timesteps)
   ```

2. **Normalisation** (softmax) :
   ```python
   attention_weights = softmax(scores)
   # Somme = 1 pour chaque position du décodeur
   ```

3. **Vecteur de contexte** (moyenne pondérée) :
   ```python
   context = dot(attention_weights, encoder_outputs)
   # Shape: (batch, decoder_timesteps, latent_dim)
   ```

**Code squelette :**
```python
# Scores d'attention
attention_scores = Dot(axes=[2, 2])([decoder_outputs, encoder_outputs])

# Poids d'attention (normalisation)
attention_weights = Softmax()(attention_scores)

# Vecteur de contexte
context_vector = Dot(axes=[2, 1])([attention_weights, encoder_outputs])
```

**Questions de réflexion :**
- Pourquoi l'attention est-elle nécessaire pour la traduction ?
- Que se passerait-il sans attention sur une phrase de 50 mots ?
- Comment les poids d'attention "apprennent-ils" où regarder ?

#### 2.3 Décodeur (3 points)

**Objectif :** Créer le décodeur qui génère la phrase anglaise

**Architecture attendue :**

```
Input → Embedding → LSTM (init avec états encodeur) → 
Attention → Concat(context, LSTM_output) → Dense → Softmax
```

**Spécifications :**

- **Couche Embedding** :
  - `input_dim` = taille du vocabulaire anglais
  - `output_dim` = 256
  - `mask_zero=True`

- **Couche LSTM** :
  - `units` = 512
  - `return_sequences=True`
  - `return_state=True`
  - `initial_state=encoder_states`

- **Mécanisme d'attention** : (voir section 2.2)

- **Concaténation** :
  - Combiner le contexte et la sortie LSTM
  - `Concatenate(axis=-1)([context, decoder_outputs])`

- **Couche Dense** :
  - `units` = taille du vocabulaire anglais
  - `activation='softmax'`

**Code squelette :**
```python
decoder_inputs = Input(shape=(None,), name='decoder_input')
dec_emb = Embedding(...)(decoder_inputs)
decoder_lstm = LSTM(..., return_sequences=True, return_state=True)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)

# Attention (voir section 2.2)
# ...

# Concaténation
decoder_combined = Concatenate(axis=-1)([context_vector, decoder_outputs])

# Prédiction
decoder_dense = Dense(vocab_size_en, activation='softmax')
decoder_outputs = decoder_dense(decoder_combined)
```

**Questions de réflexion :**
- Pourquoi concaténer le contexte et la sortie LSTM ?
- Que représente la sortie du softmax ?

### PARTIE 3 : ENTRAÎNEMENT (4 points)

#### 3.1 Compilation du modèle

**Tâches :**

1. Créer le modèle d'entraînement complet :
   ```python
   model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
   ```

2. Compiler avec :
   - **Optimiseur** : `'adam'` (recommandé) ou `'rmsprop'`
   - **Loss** : `'sparse_categorical_crossentropy'`
   - **Métrique** : `'accuracy'`

**Questions de réflexion :**
- Pourquoi `sparse_categorical_crossentropy` et non `categorical_crossentropy` ?
- Quelle est la différence entre Adam et RMSprop ?

#### 3.2 Callbacks et optimisation

**Objectif :** Améliorer l'entraînement avec des callbacks

**Callbacks obligatoires :**

1. **EarlyStopping** :
   - Surveiller `val_loss`
   - `patience=5` (attendre 5 epochs sans amélioration)
   - `restore_best_weights=True`

2. **ModelCheckpoint** :
   - Sauvegarder dans `'best_model.keras'`
   - `save_best_only=True`

3. **ReduceLROnPlateau** (optionnel mais recommandé) :
   - Réduire le learning rate si plateau
   - `factor=0.5`, `patience=3`

**Code squelette :**
```python
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

callbacks = [
    EarlyStopping(...),
    ModelCheckpoint(...),
    ReduceLROnPlateau(...)
]
```

#### 3.3 Entraînement

**Paramètres recommandés :**

- `batch_size` : 64
- `epochs` : 100 (sera probablement arrêté avant par EarlyStopping)
- `validation_split` : 0.2 (20% pour validation)

**Stratégie progressive :**

1. **Phase 1 - Debug** (5 minutes) :
   - 100-500 exemples
   - 10 epochs
   - Vérifier que tout fonctionne

2. **Phase 2 - Itération** (30 minutes) :
   - 1000-5000 exemples
   - 50 epochs
   - Ajuster les hyperparamètres

3. **Phase 3 - Finale** (2-3 heures) :
   - 10,000-50,000 exemples
   - 100 epochs avec early stopping
   - Résultats pour le rapport

**Code squelette :**
```python
history = model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    batch_size=64,
    epochs=100,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)
```

### PARTIE 4 : INFÉRENCE ET ÉVALUATION (4 points)

#### 4.1 Modèles d'inférence

**Problème :** À l'entraînement, on utilise teacher forcing (on donne les vraies réponses). À l'inférence, on doit générer mot par mot sans connaître la suite.

**Solution :** Créer deux modèles séparés pour l'inférence

**Modèle 1 - Encodeur d'inférence :**
```python
encoder_model = Model(encoder_inputs, [encoder_outputs, state_h, state_c])
```

**Modèle 2 - Décodeur d'inférence :**

Entrées :
- Le dernier mot généré
- Les outputs de l'encodeur (pour l'attention)
- Les états cachés précédents (h, c)

Sorties :
- Prédiction du prochain mot
- Nouveaux états cachés

**Code squelette :**
```python
# Inputs
encoder_outputs_inf = Input(shape=(None, latent_dim))
decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))

# Forward pass avec les inputs d'inférence
# ...

# Modèle
decoder_model = Model(
    [decoder_inputs, encoder_outputs_inf, decoder_state_input_h, decoder_state_input_c],
    [decoder_outputs, state_h, state_c]
)
```

#### 4.2 Fonction de décodage

**Objectif :** Traduire une phrase française en générant mot par mot

**Algorithme :**

```
1. Encoder la phrase française → obtenir encoder_outputs et états (h, c)
2. Initialiser le premier token avec <sos>
3. Tant que pas de <eos> et longueur < max :
   a. Prédire le prochain mot avec decoder_model
   b. Prendre le mot le plus probable (greedy decoding)
   c. Ajouter le mot à la traduction
   d. Utiliser ce mot comme entrée pour le prochain timestep
   e. Mettre à jour les états
4. Retourner la traduction
```

**Code squelette :**
```python
def decode_sequence(input_seq):
    # Étape 1 : Encoder
    enc_outputs, h, c = encoder_model.predict(input_seq)
    
    # Étape 2 : Initialiser avec <sos>
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = tokenizer_en.word_index['<sos>']
    
    decoded_sentence = ''
    stop_condition = False
    
    # Étape 3 : Boucle de génération
    while not stop_condition:
        # a. Prédire
        output_tokens, h, c = decoder_model.predict([target_seq, enc_outputs, h, c])
        
        # b. Mot le plus probable
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = tokenizer_en.index_word.get(sampled_token_index, '')
        
        # c. Ajouter à la traduction
        if sampled_word != '<eos>':
            decoded_sentence += sampled_word + ' '
        
        # d. Condition d'arrêt
        if sampled_word == '<eos>' or len(decoded_sentence.split()) >= max_len:
            stop_condition = True
        
        # e. Prochaine entrée
        target_seq[0, 0] = sampled_token_index
    
    return decoded_sentence.strip()
```

#### 4.3 Évaluation

**Métriques obligatoires :**

1. **Exact Match Accuracy** :
   - Pourcentage de traductions parfaitement correctes
   - Simple mais très stricte

2. **BLEU Score** :
   - Métrique standard en traduction
   - Compare les n-grams avec la référence
   - Installation : `pip install nltk`
   - Utilisation :
     ```python
     from nltk.translate.bleu_score import sentence_bleu
     
     reference = [['i', 'eat', 'an', 'apple']]
     candidate = ['i', 'eat', 'an', 'apple']
     score = sentence_bleu(reference, candidate)
     ```

**Évaluation attendue :**

Tester sur au moins 50-100 exemples du set de validation et calculer :
- Accuracy exacte
- BLEU score moyen
- Temps moyen par traduction

**Questions de réflexion :**
- Pourquoi l'exact match est-il si strict ?
- Que mesure vraiment le BLEU score ?
- Comment interpréter un BLEU de 25 vs 35 ?

---

### PARTIE 5 : ANALYSE ET RAPPORT (bonus)

#### 5.1 Visualisations

**Obligatoire :**
1. Courbes de loss (train et validation)
2. Courbes d'accuracy (train et validation)

**Optionnel (bonus) :**
3. Heatmap des poids d'attention pour quelques exemples
4. Distribution des longueurs de phrases
5. Vocabulaire : mots les plus fréquents

#### 5.2 Analyse des résultats

**Analyser :**

1. **Convergence** :
   - À quelle epoch le modèle converge-t-il ?
   - Y a-t-il du sur-apprentissage (overfitting) ?

2. **Qualité des traductions** :
   - Donner 10 exemples : 5 bonnes et 5 mauvaises traductions
   - Analyser pourquoi certaines traductions échouent

3. **Patterns d'attention** :
   - Observer les poids d'attention
   - Y a-t-il un alignement logique source-cible ?

4. **Limitations** :
   - Quels types de phrases sont difficiles ?
   - Pourquoi ?


## RESSOURCES ET CONSEILS

### Ressources techniques

**Documentation :**
- [Keras LSTM](https://keras.io/api/layers/recurrent_layers/lstm/)
- [Keras Embedding](https://keras.io/api/layers/core_layers/embedding/)
- [Blog Keras - Seq2Seq](https://blog.keras.io/a-ten-minute-introduction-to-sequence-to-sequence-learning-in-keras.html)

**Papers :**
- [Seq2Seq (Sutskever et al., 2014)](https://arxiv.org/abs/1409.3215)
- [Attention (Bahdanau et al., 2014)](https://arxiv.org/abs/1409.0473)

**Tutoriels :**
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [Understanding LSTM](http://colah.github.io/posts/2015-08-Understanding-LSTMs/)

### Conseils pratiques

**Performance :**
- Commencez avec un petit dataset (1000 phrases)
- Utilisez un GPU si disponible (Google Colab gratuit)
- Surveillez la RAM (limitez `num_samples` si nécessaire)

**Debugging :**
- Vérifiez les shapes à chaque étape avec `print(tensor.shape)`
- Testez sur un seul exemple avant le batch complet
- Utilisez `model.summary()` pour vérifier l'architecture

**Optimisation :**
- Si loss ne descend pas : réduire le learning rate
- Si overfitting : ajouter du dropout, plus de données
- Si underfitting : augmenter la capacité (latent_dim)

**Temps de calcul :**
- 1000 phrases : ~5-10 minutes
- 10,000 phrases : ~1 heure
- 50,000 phrases : ~3-4 heures

### Pièges à éviter

**Erreur 1 : Mauvais découpage decoder input/target**
```python
# FAUX (enlève des phrases !)
decoder_input = target_sequences[:-1]
decoder_target = target_sequences[1:]

# CORRECT (enlève un token par séquence)
for seq in target_sequences:
    decoder_input.append(seq[:-1])
    decoder_target.append(seq[1:])
```

**Erreur 2 : Oublier mask_zero**
```python
# Sans mask_zero, le padding est traité comme un mot réel
Embedding(vocab_size, 256, mask_zero=True)  # CORRECT
```

**Erreur 3 : Mauvaise variable à l'inférence**
```python
# FAUX
decoder_lstm(dec_outputs_inf, ...)  # Variable pas encore définie !

# CORRECT
decoder_lstm(dec_emb_inf, ...)  # Utiliser l'embedding
```
