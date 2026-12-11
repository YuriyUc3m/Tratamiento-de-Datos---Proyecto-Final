# Análisis temático de proyectos de investigación H2020 (CORDIS)

**Proyecto final · Procesamiento de Datos · Máster en Ingeniería de Telecomunicación**
Autores: *Hao Zhou* · *Yuriy Alejandro Moreno*

> Este README es el informe del proyecto. Todas las figuras y tablas en las que se apoya la discusión están incluidas aquí; el código completo está en `notebooks/`.

## Resumen

Se clasifican los resúmenes de 31.982 proyectos H2020 en 39 áreas temáticas (nivel 2 de EuroSciVoc) y, como control, en 6 categorías (nivel 1). Se comparan tres representaciones del texto (TF-IDF, Word2Vec y embeddings de BERT), dos algoritmos (regresión logística y una red neuronal en PyTorch) y el fine-tuning de BERT, con una partición única, hiperparámetros elegidos solo con validación y test usado una sola vez al final. Resultados principales:

- **Mejor modelo (elegido por validación): BERT con fine-tuning**, con macro-F1 0,424 y accuracy 0,608 en test (39 clases), frente a 0,005 y 0,108 del baseline.
- **TF-IDF supera claramente a Word2Vec y a BERT congelado** (+0,085 a +0,123 de macro-F1), y la red neuronal no mejora a la regresión logística. En macro-F1, el fine-tuning **empata** con TF-IDF + regresión logística (0,424 frente a 0,421); gana en accuracy (+0,087).
- **La etiqueta es ambigua:** solo el 32 % de los proyectos pertenece a una única área de nivel 2. En el 54,8 % de los errores la clase predicha es otra de las áreas del propio proyecto; la accuracy «permisiva» es 82,3 % frente a 60,8 %.
- **Con 6 clases (nivel 1)** las métricas suben mucho (macro-F1 0,697 y accuracy 0,739 para el fine-tuning) y la ventaja de TF-IDF sobre las otras representaciones se reduce varias veces.
- **Extensión:** sin leer los resúmenes (solo con coste, financiación, duración y países) se obtiene ≈ 12–13 % de la mejora del texto sobre el baseline, y añadir los metadatos al texto no mejora el resultado.

---

## 1. Descripción del problema y del conjunto de datos

### 1.1 Datos
El conjunto procede del portal de datos de la UE (CORDIS, proyectos H2020): `projects.xlsx` contiene 35.378 proyectos con 19 variables (resumen, título, fechas, coste, financiación UE, país coordinador, códigos de categoría EuroSciVoc…). `SciVocCodes.xlsx` es el «diccionario» de la taxonomía EuroSciVoc: da, para cada código, su nombre y su ruta jerárquica (p. ej. `/23/45/289`), que permite subir de un código concreto a su ancestro de nivel 1 o de nivel 2. Los ficheros de datos **no se incluyen** en el repositorio.

### 1.2 Problema de clasificación
- **Objetivo:** el ancestro de **nivel 2** del **primer** código EuroSciVoc del proyecto que llegue al menos a ese nivel (39 clases). Como control se usa el nivel 1 (6 clases), la raíz del mismo término.
- Se descartan los proyectos sin ningún código válido: **quedan 31.982 (90,40 %)**; el enunciado indica ≈ 90,31 %. La diferencia (unos 32 proyectos) no se ha podido atribuir a ninguna causa y no afecta a las conclusiones. Los eliminados son sobre todo los 3.326 proyectos sin ningún código EuroSciVoc (9,4 %).
- **Aviso sobre las etiquetas.** Los términos EuroSciVoc se sugirieron con herramientas automáticas a partir del mismo texto que se usa como entrada, y solo el **32 %** de los proyectos tiene todos sus términos en una única área de nivel 2 (47 % en nivel 1): elegir «el primer código» es en parte arbitrario, por lo que hay un **techo de rendimiento** y no se persiguen cifras cercanas al 100 %.

### 1.3 Análisis exploratorio (`notebooks/01_analisis_exploratorio.ipynb`)

**Distribución de la variable objetivo y baseline.** Hay un fuerte desbalance: de 3.464 proyectos (*biological sciences*) a 9 (*other medical sciences*), una proporción de 385 a 1. El *baseline* (predecir siempre la clase mayoritaria) da accuracy 0,108 y macro-F1 0,005 en nivel 2, y 0,392 y 0,094 en nivel 1. Que un clasificador que no aprende nada llegue al 39 % de accuracy en nivel 1 muestra por qué **la accuracy sola no es suficiente** y se usa el macro-F1 y el desglose por clase.

![Distribución de clases](figures/01_distribucion_clases.png)

**Estadísticas básicas.** Los resúmenes tienen de media 265 palabras (σ ≈ 42; mínimo 1, máximo 587), muy concentrados entre 250 y 300. Los proyectos empiezan entre 2014 y 2022, con unos 4.500–4.800 al año entre 2015 y 2019. Lideran como país coordinador Reino Unido (≈ 5.000), España (≈ 3.900), Alemania, Francia, Italia y Países Bajos.

![Estadísticas básicas](figures/02_estadisticas_basicas.png)
![Clases por año](figures/03_clases_por_anio.png)

**Texto.** Los términos más frecuentes son genéricos de cualquier proyecto de investigación (*project, new, research, development…*) y no dicen nada del tema; se tratan podando los términos que aparecen en demasiados documentos.

![Términos frecuentes](figures/04_terminos_frecuentes.png)
![Nube de palabras](figures/05_nube_palabras.png)

---

## 2. Metodología

### 2.1 Partición train / validación / test
Una **única partición** para todo el proyecto, hecha una sola vez en el notebook 01 y **antes de ajustar**: estratificada por la clase de nivel 2, semilla 42, 70 / 15 / 15 %.

| Partición | Proyectos |
|---|---|
| Train | 22.387 |
| Validación | 4.797 |
| Test | 4.798 |

Todo parámetro estimado a partir de datos (vocabulario, pesos IDF, embeddings Word2Vec propios, escaladores) se ajusta **solo con train**. Los hiperparámetros se eligen **solo con validación**; **test se evalúa una sola vez al final** y ninguna decisión se toma con él. Limitación: hay 21 resúmenes duplicados que podrían caer en particiones distintas (efecto despreciable).

### 2.2 Representaciones (`02_representaciones.ipynb`, `02b_embeddings_bert_colab.ipynb`)

**Preprocesamiento (TF-IDF y Word2Vec).** spaCy (`en_core_web_sm`, sin parser ni NER), en este orden: tokenización, minúsculas, se conservan solo tokens alfabéticos que no sean stopwords y tengan más de 2 caracteres, y lematización. Reduce cada resumen de 265 a 156 palabras de media. La poda del vocabulario por frecuencia de documento se hace después, solo con train. Un resumen queda sin ningún lema y cinco con menos de 5; se conservan para mantener los mismos 31.982 proyectos.

| Representación | Dimensión | Detalle |
|---|---|---|
| **TF-IDF** | 16.990 (dispersa) | `min_df=5` (descarta términos en menos de 5 resúmenes), `max_df=0,5`, `sublinear_tf`, norma ℓ2; ajustado con train. El vocabulario pasa de 77.535 a 16.993 términos con `min_df`; `max_df` solo elimina 3 (*develop, new, project*). |
| **Word2Vec** | 200 | Entrenado **con este corpus, solo con train** (skip-gram, ventana 5, `min_count=5`, 10 épocas; vocabulario de 22.825 palabras). Vector del documento = **media** de los vectores de sus palabras. **OOV:** se omiten (2,58 % de los tokens en train, 3,58 % en val y 3,55 % en test); un único documento (en test) queda sin ninguna palabra utilizable y recibe el vector nulo. |
| **BERT** | 768 | `bert-base-uncased` **congelado**, sobre el texto **sin preprocesar**. Vector del documento = **media de los vectores de la última capa sobre los tokens reales** (se excluye el relleno). Los resúmenes tienen de media 355 tokens (máximo 838); solo **28 (0,09 %)** superan los 512 del modelo y se **truncan**. |

Los vectores densos se guardan sin estandarizar; el `StandardScaler` (ajustado con train) se aplica dentro del modelado.

### 2.3 Modelos y búsqueda de hiperparámetros (`03_modelado.ipynb`, `03b_finetuning_colab.ipynb`)

| Modelo | Hiperparámetros explorados |
|---|---|
| **Regresión logística** (scikit-learn), una por representación | `C` ∈ {1, 10, 100} (TF-IDF) o {0,01, 0,1, 1, 10} (Word2Vec y BERT); `class_weight` ∈ {ninguno, `balanced`}. Las densas llevan `StandardScaler` dentro del `Pipeline`. |
| **MLP en PyTorch**, uno por representación | Entrada → `Linear` → ReLU → Dropout → `Linear` (39 salidas); neuronas ∈ {128, 512}, dropout ∈ {0,3, 0,6}, pérdida con o sin pesos de clase; Adam (lr 1e-3), lotes de 256, hasta 30 épocas con parada temprana por macro-F1 en validación (paciencia 5) y pesos de la mejor época. La matriz TF-IDF se convierte a densa solo por lotes. |
| **Fine-tuning de BERT** (Hugging Face `Trainer`) | `bert-base-uncased` con capa de clasificación nueva, texto sin preprocesar truncado a 512 tokens, 3 épocas, lote 16, fp16; lr ∈ {2e-5, 5e-5}; mejor época por macro-F1 en validación. Sin pesos de clase. |

**Selección:** la regresión logística se busca con `GridSearchCV` + `PredefinedSplit` (se entrena con train y se puntúa en validación, sin validación cruzada: sobre TF-IDF ya calculado, los pliegues compartirían información) con macro-F1 como criterio. Para el MLP y el fine-tuning se prueban todas las combinaciones y se elige la de mayor macro-F1 en validación. El **«mejor modelo» se elige siempre por validación**.

### 2.4 Métricas e incertidumbre (`04_evaluacion.ipynb`)
Se reportan **macro-F1** (métrica principal: todas las clases pesan igual), **accuracy** y el desglose por clase. Para saber cuándo una diferencia es interpretable:
- **Accuracy:** error estándar de una proporción, √(p(1−p)/n). Con n ≈ 4.800 y p ≈ 0,5: **±0,014** para una accuracy y **±0,02** para la diferencia de dos.
- **Macro-F1:** no hay fórmula sencilla; como escala orientativa se usa la **mayor discrepancia entre el macro-F1 de validación y el de test** de un mismo modelo (0,027 en nivel 2; 0,043 en nivel 1). Es un criterio práctico, no un test estadístico.

---

## 3. Resultados experimentales y discusión

### 3.1 Selección de hiperparámetros (validación)

| Modelo | Configuración elegida | macro-F1 val | accuracy val |
|---|---|---|---|
| BERT + fine-tuning | lr = 5e-5, 3 épocas | **0,429** | 0,598 |
| TF-IDF + regresión logística | C = 10, `balanced` | 0,393 | 0,512 |
| TF-IDF + MLP | 512 neuronas, dropout 0,6, ponderada | 0,390 | 0,504 |
| Word2Vec + MLP | 512, dropout 0,3, sin ponderar | 0,326 | 0,480 |
| BERT + MLP | 512, dropout 0,6, ponderada | 0,318 | 0,408 |
| Word2Vec + regresión logística | C = 0,1, sin pesos | 0,313 | 0,463 |
| BERT + regresión logística | C = 0,01, sin pesos | 0,303 | 0,458 |
| Baseline (clase mayoritaria) | — | 0,005 | 0,108 |

(Con lr = 2e-5, el fine-tuning obtiene 0,363 y 0,583.)

**Curvas de validación de la regresión logística.** En TF-IDF, a partir de `C = 10` el macro-F1 en train es 0,92–1,00 mientras el de validación no mejora: sobreajuste con ~17.000 variables y 22.387 documentos. Los pesos de clase ayudan siempre en TF-IDF (+0,069, +0,029 y +0,015 con C = 1, 10 y 100), pero en Word2Vec y BERT el mejor resultado es sin pesos. En BERT el mejor `C` es el menor de la rejilla (0,01): su óptimo real podría estar más allá (limitación).

![Curvas de validación de la regresión logística](figures/06_curvas_validacion_logreg_y2.png)

**Curvas de entrenamiento del MLP.** En TF-IDF la pérdida de validación toca fondo hacia la época 9–10 y luego sube (sobreajuste); en Word2Vec y BERT la pérdida de train sigue bajando mientras la de validación queda plana, y el macro-F1 de validación oscila ±0,01–0,015 de una época a otra (nivel de ruido de la métrica). Las diferencias entre configuraciones de MLP son del orden de ese ruido, por lo que no se interpreta cuál «gana». Con pérdida ponderada, la accuracy baja 3–9 puntos en Word2Vec y BERT sin una mejora consistente del macro-F1.

![Curvas de entrenamiento del MLP](figures/07_curvas_entrenamiento_mlp_y2.png)
![Comparación en validación](figures/08_comparacion_validacion_y2.png)

**Curvas del fine-tuning.** En los dos learning rates, el macro-F1 de validación sube en cada época (lr 5e-5: 0,329 → 0,382 → 0,429; lr 2e-5: 0,289 → 0,341 → 0,363); con 2e-5 el modelo no ha convergido en 3 épocas, y con 5e-5 la pérdida de validación se estabiliza entre las épocas 2 y 3 mientras la de train sigue bajando.

![Curvas del fine-tuning](figures/09_curvas_finetuning_y2.png)

### 3.2 Resultados en test (nivel 2, 39 clases)

| Modelo | macro-F1 test | accuracy test | macro-F1 val |
|---|---|---|---|
| **BERT + fine-tuning** | **0,4241** | **0,6080** | 0,4292 |
| TF-IDF + regresión logística | 0,4205 | 0,5215 | 0,3933 |
| TF-IDF + MLP | 0,4075 | 0,5215 | 0,3896 |
| Word2Vec + MLP | 0,3229 | 0,4821 | 0,3261 |
| Word2Vec + regresión logística | 0,3103 | 0,4600 | 0,3128 |
| BERT + MLP | 0,3063 | 0,4002 | 0,3175 |
| BERT + regresión logística | 0,2974 | 0,4608 | 0,3026 |
| Baseline (clase mayoritaria) | 0,0050 | 0,1084 | — |

![Comparación en test](figures/11_comparacion_test_y2.png)

Criterios de ruido: ±0,02 en accuracy y 0,027 en macro-F1.

- **Representaciones.** Con el mismo algoritmo, TF-IDF supera a Word2Vec y a BERT por 0,085–0,123 de macro-F1 y 0,04–0,12 de accuracy, muy por encima del ruido. Entre Word2Vec y BERT congelado las diferencias (+0,013 y +0,017) no superan el ruido: no se pueden ordenar.
- **Algoritmos.** La red neuronal no aporta una ventaja consistente sobre la regresión logística: en TF-IDF, −0,013 de macro-F1 y exactamente los mismos aciertos (2.502 cada uno); en Word2Vec (+0,013) y BERT (+0,009), dentro del ruido. En BERT, el MLP pierde 0,061 de accuracy porque se entrenó con pérdida ponderada.
- **Fine-tuning.** Mejora mucho sobre BERT congelado (+0,118 a +0,127 de macro-F1). Frente al mejor modelo sin fine-tuning según validación (TF-IDF + regresión logística), gana en accuracy (0,608 frente a 0,521; +0,087, muy por encima de ±0,02) pero **empata en macro-F1** (+0,004). La ventaja de +0,036 que se veía en validación **no se confirma en test**: TF-IDF sube de 0,393 a 0,421 al pasar a test, mientras el fine-tuning se queda en 0,429 → 0,424. Una posible explicación (no comprobada) es que la mejor regresión logística se entrenó con pesos de clase balanceados, que favorecen a las clases pequeñas, y el fine-tuning no.
- **La métrica importa.** BERT + MLP es el último por accuracy (0,400) y el sexto de siete por macro-F1: reparte los aciertos de otra forma entre clases grandes y pequeñas.

### 3.3 Desglose por clase (mejor modelo por validación: BERT + fine-tuning)

El rendimiento depende mucho del tamaño de la clase (correlación de Spearman 0,88 entre soporte y F1):

| Clases por nº de proyectos en test | Nº de clases | F1 medio |
|---|---|---|
| ≥ 200 | 10 | 0,64 |
| 50–199 | 10 | 0,55 |
| 10–49 | 13 | 0,33 |
| < 10 | 6 | 0,06 |

Las mejores clases son *clinical medicine* (0,70), *physical sciences* (0,69), *social geography* (0,68), *basic medicine* (0,67) y *medical biotechnology* (0,66); entre las clases con al menos 100 ejemplos, el peor F1 es 0,56. Seis clases tienen F1 = 0: *other medical sciences* (1 ejemplo en test), *environmental biotechnology* (4), *agricultural biotechnology* (5), *media and communications* (6), *other humanities* (9) e *industrial biotechnology* (14); las cinco primeras tienen menos de 10 ejemplos, por lo que su F1 individual no es interpretable. Solo *other medical sciences* y *media and communications* tienen F1 = 0 en **todos** los modelos. La brecha entre accuracy (0,608) y macro-F1 (0,424) refleja que la accuracy la dominan las clases grandes y el macro-F1 promedia también las pequeñas.

![F1 por clase](figures/12_f1_por_clase_y2.png)

### 3.4 Matriz de confusión y análisis de errores

La matriz (normalizada por filas; clases ordenadas por categoría de nivel 1, con las líneas separando las categorías) muestra una diagonal clara. Las clases grandes se confunden sobre todo con vecinas de su propia categoría (p. ej., *basic medicine* ↔ *clinical medicine*), y las pequeñas se «absorben» en clases grandes próximas (*other humanities* → *history and archaeology*; *media and communications* → *computer and information sciences*).

![Matriz de confusión](figures/14_matriz_confusion_y2.png)

El mejor modelo falla en 1.881 de 4.798 proyectos (39,2 %). Se mide si la clase predicha es «hermana» de la real (misma categoría de nivel 1) y si es otra de las áreas de nivel 2 del propio proyecto, es decir, una de las categorías **descartadas** al quedarse solo con el primer código:

| Medida (sobre los errores) | Valor | Referencia |
|---|---|---|
| La clase predicha es hermana de la real | 35,0 % | 21,0 % esperado por azar |
| La clase predicha es otra área del propio proyecto | 54,8 % (1.031 errores) | — |
| Errores que no son hermanas ni áreas del proyecto | 30,7 % de los errores (578; 12,0 % del test) | — |

- La **accuracy «permisiva»** (se da por buena una predicción que coincida con cualquier área del proyecto) es **82,3 %** frente a 60,8 % de la estricta. No es una métrica de evaluación ni un techo estricto, pero indica que alrededor de la mitad de los errores son ambigüedad de la etiqueta y no un fallo puro del modelo.
- La accuracy estricta baja al aumentar el número de áreas del proyecto (72,4 % con 1 área —n = 1.541—, 63,4 % con 2, 52,8 % con 3 y 40,9 % con 4 o más), mientras la permisiva se mantiene en 86–88 % a partir de 2 áreas. Aun así, en proyectos inequívocos el modelo falla el 27,6 %, y ese error no se puede atribuir a ambigüedad.
- Los errores son más «hermanos» que el azar (≈ 1,7 veces), pero el 65 % cruza de rama. Entre los pares más confundidos hay 7 de hermanas y 8 de no hermanas entre 15; en 12 de ellos la mitad o más de los proyectos mal clasificados tienen la clase predicha entre sus áreas. Son temas próximos que la taxonomía separa (p. ej., *electrical engineering* → *computer and information sciences*, 29 proyectos; *biological sciences* → *basic medicine*, 29), por lo que «hermana» es una medida tosca de cercanía temática.

### 3.5 Nivel 1 de la jerarquía (6 clases)

Se repitió el procedimiento completo (misma partición, misma búsqueda de hiperparámetros) con las 6 categorías de nivel 1.

| Modelo | macro-F1 test | accuracy test |
|---|---|---|
| **BERT + fine-tuning** | **0,6969** | **0,7388** |
| TF-IDF + MLP | 0,6329 | 0,6755 |
| TF-IDF + regresión logística | 0,6256 | 0,6653 |
| Word2Vec + MLP | 0,6147 | 0,6669 |
| BERT + regresión logística | 0,6123 | 0,6536 |
| BERT + MLP | 0,6109 | 0,6559 |
| Word2Vec + regresión logística | 0,5900 | 0,6471 |
| Baseline (clase mayoritaria) | 0,0938 | 0,3918 |

![Ranking de las representaciones en los dos niveles](figures/13_ranking_niveles.png)

- **Más fácil, mejores métricas.** El fine-tuning pasa de 0,424 a 0,697 de macro-F1 y de 0,608 a 0,739 de accuracy. Respecto al baseline, la ganancia de macro-F1 crece (+0,419 → +0,603) y la de accuracy baja (+0,500 → +0,347), porque con 6 clases el baseline ya acierta el 39 %.
- **¿Cambia el ranking de las tres representaciones?** Con MLP el orden es el mismo en los dos niveles (TF-IDF > Word2Vec > BERT). Con regresión logística, Word2Vec y BERT intercambian puesto, pero esa diferencia no supera el ruido en ninguno de los dos niveles. Lo que sí cambia es la **ventaja de TF-IDF**: de 0,085–0,123 de macro-F1 en nivel 2 (muy por encima del ruido) a 0,013–0,036 en nivel 1, y de 0,04–0,12 a ≤ 0,020 de accuracy (ninguna supera ±0,02). A esta granularidad **las tres representaciones quedan prácticamente empatadas** (firme en accuracy; en macro-F1 depende del criterio: el umbral de nivel 1, 0,043, lo fija un único modelo, y con uno más ajustado, ≈ 0,016, algunas diferencias de TF-IDF sí lo superarían).
- **Fine-tuning:** en nivel 1 gana en las dos métricas: +0,064 de macro-F1 y +0,063 de accuracy sobre el mejor modelo sin fine-tuning por validación (TF-IDF + MLP).
- La accuracy de nivel 1 obtenida subiendo las predicciones de nivel 2 a su rama es 74,5 %, prácticamente igual a la del modelo entrenado directamente con 6 clases (73,9 %): entrenar con la etiqueta gruesa no mejoró sobre usar la fina y agrupar.

### 3.6 Extensión: ¿qué aporta el texto? (`05_extension_metadatos.ipynb`)

Se comparan tres clasificadores con la misma partición: solo metadatos, solo texto (TF-IDF + regresión logística) y texto + metadatos (el mismo clasificador y los mismos hiperparámetros que el de solo texto, de modo que la única diferencia es la entrada). Metadatos usados (los cinco que cita el enunciado): logaritmo del coste, logaritmo de la contribución UE, duración en días, número de países participantes y país coordinador. **No** se usan `topic`, `masterCall` ni `fundingScheme`, que describen el tema o la convocatoria directamente. Para solo metadatos se probaron regresión logística, random forest y random forest sin pesos de clase, y se eligió por validación el último.

| Modelo | macro-F1 test | accuracy test |
|---|---|---|
| Baseline | 0,0050 | 0,1084 |
| Solo metadatos (random forest sin pesos) | 0,0540 | 0,1622 |
| Solo texto (TF-IDF + regresión logística) | 0,4205 | 0,5215 |
| Texto + metadatos | 0,4012 | 0,5160 |

![Extensión: metadatos](figures/15_extension_metadatos.png)

- **Sin leer los resúmenes se obtiene muy poco:** los metadatos logran ≈ 12 % (macro-F1: +0,049 de +0,415) y ≈ 13 % (accuracy: +0,054 de +0,413) de la mejora del texto sobre el baseline. Es una mejora pequeña pero distinguible del baseline.
- **Los metadatos no aportan nada al texto:** texto + metadatos − solo texto = −0,019 de macro-F1 y −0,005 de accuracy, dentro del ruido (0,027 y ±0,02); el signo es el mismo en validación.
- **Variables:** en el random forest, la duración (0,261), la contribución UE (0,260) y el coste (0,256) reciben ≈ 26 % de la importancia cada una, el país coordinador 0,132 y el número de países 0,091. No se puede concluir cuál es la más informativa: la importancia por impureza favorece a las variables continuas, y coste y contribución están muy relacionados.
- Interpretación plausible (no comprobada): estos metadatos describen *cómo es* el proyecto (tamaño, tipo) más que *de qué trata*.

---

## 4. Conclusiones y limitaciones

**Conclusiones**
1. Todos los modelos superan con mucha diferencia el baseline. El mejor modelo por validación es **BERT con fine-tuning** en los dos niveles (test: macro-F1 0,424 y accuracy 0,608 con 39 clases; 0,697 y 0,739 con 6).
2. En 39 clases, **TF-IDF supera claramente a Word2Vec y a BERT congelado**, que no se pueden ordenar entre sí; la red neuronal no mejora a la regresión logística; y el fine-tuning mejora mucho sobre BERT congelado, pero solo **empata en macro-F1** con TF-IDF (gana en accuracy).
3. Al pasar a 6 clases todas las métricas suben y la ventaja de TF-IDF se reduce varias veces; el fine-tuning gana en ambas métricas.
4. El rendimiento depende del tamaño de la clase: el macro-F1 está limitado sobre todo por las clases con muy pocos ejemplos.
5. Una parte importante del error es ambigüedad de la etiqueta (54,8 % de los errores caen en otra área del propio proyecto), aunque en proyectos inequívocos el modelo sigue fallando el 27,6 %.
6. Los metadatos, solos, aportan muy poco (≈ 12–13 % de la mejora del texto) y no complementan al texto.

**Limitaciones**
- Los criterios de ruido son **orientativos** (error estándar de la accuracy y discrepancia val−test del macro-F1), no un test estadístico, y no se corrigen por comparaciones múltiples; el umbral de macro-F1 de nivel 1 depende de un único modelo.
- Hay **una sola semilla por modelo**: no se ha medido la variabilidad del entrenamiento.
- Cada modelo es el mejor de pocas configuraciones elegidas sobre el mismo conjunto de validación (valores de validación algo optimistas); la exploración fue acotada (la regresión logística sobre BERT tiene su óptimo en el borde de la rejilla, TF-IDF usa solo unigramas, el fine-tuning se probó con pocos learning rates y 3 épocas).
- `bert-base-uncased` es un modelo de propósito general y se trunca a 512 tokens (0,09 % de los resúmenes).
- Las clases con muy pocos ejemplos en test (*other medical sciences*: 1) hacen que sus métricas individuales sean muy ruidosas.
- La etiqueta única (primer código) impone un techo de rendimiento; «hermana» se define solo por el nivel 1 de la taxonomía, una medida tosca.

---

## 5. Reproducibilidad

**Estructura**
```
notebooks/   01_analisis_exploratorio · 02_representaciones · 02b_embeddings_bert_colab · 03_modelado ·
             03b_finetuning_colab · 04_evaluacion · 05_extension_metadatos
figures/     figuras generadas por los notebooks
results/     predicciones y tablas de resultados de los modelos (las lee el notebook 04)
data/        datos
```

**Entorno.** Python 3.12; `pip install pandas numpy scipy openpyxl matplotlib seaborn scikit-learn wordcloud spacy gensim jupyter torch transformers datasets accelerate` y `python -m spacy download en_core_web_sm` (con Python 3.14 la instalación de `gensim` falla porque no hay instalador precompilado; se usó Python 3.12).

Todo el aleatorio usa la semilla 42 (partición, Word2Vec, regresión logística, MLP, fine-tuning, random forest).

---
