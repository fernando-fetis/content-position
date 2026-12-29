#import "/docs/notes/style.typ": *

#set document(title: "Descomposición posicional-simbólica de la atención con RoPE", author: "Fernando Fetis")
#show: note.with(
  title: [Descomposición posicional-simbólica \ de la atención con RoPE],
  abstract: [Este documento estudia cuánto dependen de la posición y cuánto del contenido los logits de un cabezal de atención con RoPE. Para cada query, la matriz contrafactual de un cabezal reúne el logit de cada token del contexto puesto en cada posición, y se descompone de manera única en una constante y 3 componentes ortogonales entre sí: posicional, simbólica y de interacción. Sus varianzas ubican al cabezal en un simplex y definen su ratio posicional $P_h$. En 7 modelos base de las familias Qwen2.5 y Llama 3, casi toda la varianza es posicional o simbólica, el orden de los cabezales por $P_h$ es estable entre prompts y entre tareas de una misma longitud, y quitar la componente posicional daña más a los cabezales de mayor $P_h$, y quitar la simbólica, a los de menor $P_h$. Bajo RoPE, las componentes de cada plano de rotación tienen formas cerradas en función de su frecuencia y de la longitud del contexto, que explican por qué los planos lentos llevan sobre todo el contenido y los rápidos la posición, y por qué $P_h$ crece con la longitud. Las mismas formas dan el costo exacto, en los logits contrafactuales, de quitar la rotación de un conjunto de planos, de cabezales o de capas. De ese costo sale una regla para elegir los planos que conservan la rotación al convertir un modelo a multi-head latent attention, que se compara con las reglas publicadas, sin entrenamiento y con fine-tuning, y una regla análoga para cabezales y capas. Sin entrenamiento, y con un dieciseisavo o un octavo de los planos rotados, repartir la rotación entre las capas según ese costo pierde menos que todas las reglas publicadas que se evalúan, en las 28 ternas de modelo, corpus y longitud. Al elegir las capas que dejan de rotar, la regla pierde menos que el patrón de una de cada 4 en las 28 ternas, y menos que las últimas capas en 21.],
)

= Marco teórico <sec:framework>

== Mecanismos de atención <sec:attention>

A lo largo del documento, $h$ representará un cabezal de atención de dimensión $d_h in NN$, con proyecciones de query, de key y de value $W_Q, W_K, W_V in cal(M)_(d_h, d_"model")(RR)$ respectivamente. Además, $(x_0, ..., x_T) in (RR^(d_"model"))^(T+1)$ representará la secuencia de vectores que recibe el cabezal en las posiciones $0$ a $T$. Para un vector $x in RR^(d_"model")$, sus vectores de query, key y value se denotarán por $q(x) := W_Q x$, $k(x) := W_K x$ y $v(x) := W_V x$ respectivamente, todos en $RR^(d_h)$#footnote[Algunos modelos incluyen un término de sesgo en las proyecciones. Aquí se omite en la notación, pero $q(x)$ y $k(x)$ lo incluyen en las mediciones cuando el modelo lo tiene.]. Por último, para $N in NN$, se denotará $[N] := {1, ..., N}$.

Para 2 posiciones $i, j in {0, ..., T}$ con $j <= i$, el logit de atención que asigna la query del vector $x_i$, en la posición $i$, a la key del vector $x_j$, en la posición $j$, se denotará por $L(x_i, i, x_j, j) in RR$. De este modo, el vector de atención#footnote[El parámetro de temperatura se omite, ya que las proyecciones de query o key pueden absorberlo.] de la query en la posición $i$ corresponde a $alpha^((i)) := softmax(L(x_i, i, x_0, 0), ..., L(x_i, i, x_i, i)) in Delta^(i+1)$, donde, para $N in NN$, $Delta^N := {p in [0, 1]^N : p_1 + ... + p_N = 1}$ es el simplex de los vectores de probabilidad de largo $N$. Finalmente, la salida del cabezal $h$ en la posición $i$ es la combinación convexa de los vectores de values con los ponderadores dados por el vector de atención, $sum_(j=0)^i alpha^((i))_j v(x_j) in RR^(d_h)$.

En este trabajo se considerarán únicamente mecanismos de atención con codificación posicional relativa (o sin codificación posicional, como en NoPE), donde la distancia posicional entre los vectores de query y key entra directamente en la función de logit de atención, $L : (RR^(d_"model") times {0, ..., T})^2 -> RR$. De este modo, cada función de logit de atención define un mecanismo de atención diferente. Las elecciones usuales son:

- *NoPE*. El logit no incluye la posición:
  $
    L_"NoPE" (x_i, i, x_j, j) := frac(1, sqrt(d_h)) inner(q(x_i), k(x_j)).
  $
  Así, el cabezal solo puede recibir la posición a través de sus entradas $x_t$. En el Transformer original @vaswani2017attention, la posición se incluye al comienzo del modelo, sumando a cada embedding de token un embedding posicional absoluto (sinusoidal en el original y aprendido en GPT-2 @radford2019language), de modo que queda mezclada con el contenido en cada $x_t$. Sin ningún embedding posicional (NoPE en sentido estricto @kazemnejad2023impact), el modelo aún puede aprender la información posicional mediante la máscara causal @haviv2022transformer.

- *ALiBi* @press2022train. Inyecta la información posicional restando un múltiplo de la distancia relativa:
  $
    L_"ALiBi" (x_i, i, x_j, j) := frac(1, sqrt(d_h)) inner(q(x_i), k(x_j)) - m_h (i - j).
  $
  La pendiente $m_h > 0$ es un hiperparámetro fijo, distinto en cada cabezal de una capa. Para $H$ cabezales por capa, estas pendientes se suelen elegir según la progresión geométrica $2^(-frac(8, H)), 2^(-frac(16, H)), ..., 2^(-8)$, de razón $2^(-frac(8, H))$.

- *T5* @raffel2020exploring. Omite el factor $frac(1, sqrt(d_h))$ (lo absorbe en su inicialización) y suma un sesgo por cabezal que depende de la distancia relativa hasta un umbral máximo. Para un vector $r in RR^B$ aprendido:
  $
    L_"T5" (x_i, i, x_j, j) := inner(q(x_i), k(x_j)) + r_(I(i - j)).
  $
  $I(u) in [B]$ indica qué coordenada de $r$ se suma (@fig:t5-buckets). Cada distancia relativa menor que $frac(B, 2)$ (asumiendo $B$ par) usa una coordenada propia, mientras que las demás se agrupan en intervalos de ancho creciente (en escala logarítmica) hasta una distancia relativa máxima $u_"máx"$, desde la cual todas comparten la última coordenada. Para $u in {0, ..., T}$:
  $
    I(u) := cases(u + 1 & "si" u < frac(B, 2), frac(B, 2) + 1 + floor(frac(B, 2) dot frac(ln(2 frac(u, B)), ln(2 frac(u_"máx", B)))) & "si" frac(B, 2) <= u < u_"máx", B & "si" u >= u_"máx").
  $
  #figure(
  image("/docs/figures/t5_buckets.pdf"),
  caption: [Función $I(u)$ de T5 según la distancia relativa $u = i - j$, con $B = 32$ y $u_"máx" = 128$.],
  ) <fig:t5-buckets>
  La motivación de esta codificación posicional es usar un número fijo de parámetros para cualquier largo de contexto, y el sesgo permite distinguir con precisión las distancias cortas y de manera menos fina las distancias largas, hasta el punto en que las distancias desde $u_"máx"$ en adelante comparten una misma coordenada. Esto permite, en particular, codificar distancias mayores que las vistas durante el entrenamiento.

- *RoPE* @su2021roformer. Su motivación es incluir la posición absoluta en las queries y keys de modo que su producto interno dependa solo de sus contenidos y de su posición relativa. En 2 dimensiones, una solución es rotar la query y la key en ángulos proporcionales a sus posiciones, lo cual se puede extender a más dimensiones dividiendo los vectores $q(x), k(x) in RR^(d_h)$ en $F := frac(d_h, 2)$ planos bidimensionales, cada uno formado por un par de coordenadas consecutivas $(2f - 1, 2f)$ para $f in [F]$. De este modo, cada plano $f$ de las queries, $q^f (x) := (q(x)_(2f-1), q(x)_(2f))$, y de las keys, $k^f (x) := (k(x)_(2f-1), k(x)_(2f))$, se rota en un múltiplo de un ángulo $theta_f in [0, pi)$ (frecuencia del plano)#footnote[Se suele elegir una progresión geométrica decreciente, $theta_f = beta^(-frac(f-1, F))$ para una base $beta > 1$, la cual varía desde $theta_1 = 1$ hasta $theta_F = beta^(-frac(F-1, F)) approx frac(1, beta)$. Además, se puede incluir $theta_f = 0$ en el rango para permitir un plano sin rotación (NoPE).] dado por su posición $t$. Con la matriz de rotación en sentido antihorario, $cal(R)(phi.alt) := mat(cos phi.alt, -sin phi.alt; sin phi.alt, cos phi.alt) in cal(M)_(2)(RR)$, el logit de RoPE es
  $
    L_"RoPE" (x_i, i, x_j, j) :&= frac(1, sqrt(d_h)) sum_(f=1)^F inner(cal(R)(i theta_f) q^f (x_i), cal(R)(j theta_f) k^f (x_j)) \
                               &= frac(1, sqrt(d_h)) sum_(f=1)^F inner(cal(R)((i-j) theta_f) q^f (x_i), k^f (x_j)),
  $
  donde en la segunda igualdad se utilizó que $cal(R)(phi.alt)^top = cal(R)(-phi.alt)$ y $cal(R)(phi.alt_1)cal(R)(phi.alt_2) = cal(R)(phi.alt_1 + phi.alt_2)$. Por otro lado, identificando $RR^2$ con $CC$, el producto interno se puede escribir como $inner(u, v) = Re[u overline(v)]$ y la rotación en el plano, $u |-> cal(R)(phi.alt) u$, como $u |-> u e^(iu phi.alt)$. Luego:
  $
    L_"RoPE" (x_i, i, x_j, j) = frac(1, sqrt(d_h)) sum_(f=1)^F Re[q^f (x_i) overline(k^f (x_j)) e^(iu theta_f (i-j))].
  $ <eq:rope-logit>

Notar que ALiBi y T5 inyectan la información posicional de manera aditiva, mientras que RoPE la inyecta de manera multiplicativa dentro de cada plano. Por otro lado, si la posición se suma a la entrada del modelo (como en NoPE con embeddings absolutos), esta queda codificada en el símbolo y el logit no la aísla de manera directa#footnote[En particular, el logit contrafactual (@def:counterfactual-matrix) no depende de la posición $j$, y la posición sumada a la entrada pasa a formar parte de la componente simbólica.]. Si bien algunos trabajos combinan ambos enfoques, en la @sec:models solo se considerarán modelos que utilicen RoPE.

== Tareas <sec:tasks>

Un *prompt* es una secuencia de tokens $X = (X_0, ..., X_T) in cal(V)^(T+1)$ que se le da al modelo como entrada, donde $cal(V)$ es el vocabulario del tokenizador del modelo. En cada cabezal, el token $X_t$ está representado por el vector $x_t in RR^(d_"model")$ que el cabezal recibe en la posición $t$ (@sec:attention), el cual puede contener información de todos los tokens hasta esa posición, $X_0, ..., X_t$, producto de las capas anteriores del Transformer, incluida información sobre su posición en el prompt. Una *tarea* $D$ es una distribución $p_D (X, y)$ sobre pares formados por un prompt $X$ y la posición de la respuesta, $y in [T-1]$, donde la *respuesta* $X_y$ es el token que el modelo debería generar a continuación de $X$. Además, un texto sin pregunta se considerará como una tarea sin respuesta, con una distribución $p_D (X)$ sobre prompts. Cada experimento elige aleatoriamente los prompts de cada tarea con una semilla fija, distinta para cada tarea, de modo que siempre usa los mismos prompts para estimar las cantidades definidas sobre $p_D$ (@sec:models).

=== Formato <sec:task-format>

En todas las tareas, la respuesta es una palabra dentro de una lista, la cual depende del prompt asociado. Cada prompt está formado por 3 bloques separados por una línea en blanco, y cada bloque contiene una línea `Context:` con una lista de posibles respuestas, una línea `Question:` con la pregunta y una línea `Answer:`. Los 2 primeros bloques son ejemplos resueltos de la misma tarea (few-shot), y el último bloque termina siempre en `Answer:`, de modo que el siguiente token que debe generar el modelo es la respuesta que se espera. Por ejemplo:
#prompt-box("Context: gray blue India Canada rice red bus green three teacher bear sugar\nQuestion: Which profession is in the context?\nAnswer: teacher\n\nContext: Brazil cat bread horse ship cow gray bread teacher artist four bird\nQuestion: Which number is in the context?\nAnswer: four\n\nContext: five Mexico brown six corn nine green Spain train van horse horse\nQuestion: Which food is in the context?\nAnswer:")
cuya respuesta es `corn`. La lista del último bloque tiene $N in NN$ palabras, $(e_1, ..., e_N) in cal(V)^N$, y la respuesta es una palabra de esa lista. Además, las listas de los ejemplos resueltos tienen $min(N, 128)$ palabras#footnote[Con listas de $N$ palabras en los 3 bloques, el prompt tendría más de $3 N$ tokens. Para $N = 16384$, esto supera los 32K tokens de contexto que admiten 3 de los modelos utilizados (@tab:models).] y se eligen aleatoriamente de manera independiente.

Los ejemplos resueltos se incluyen porque los modelos utilizados no tienen instruction fine-tuning (@sec:models), por lo que se recurre a la técnica de in-context learning para que el modelo aprenda el formato de una tarea a partir de pocos ejemplos en el prompt @brown2020language. Sin estos ejemplos, un modelo base podría continuar el prompt con una oración en lugar de una palabra, o interpretar la pregunta de otra forma.

Las palabras de las listas provienen de un vocabulario $cal(W) subset cal(V)$ de 60 palabras en inglés, agrupadas en 7 categorías disjuntas. Denotando por $cal(W)_c subset cal(W)$ las palabras de la categoría $c$:
- $cal(W)_"animal" := {#raw("cat"), #raw("dog"), #raw("horse"), #raw("cow"), #raw("sheep"), #raw("bear"), #raw("mouse"), #raw("bird")}$;
- $cal(W)_"color" := {#raw("red"), #raw("blue"), #raw("green"), #raw("yellow"), #raw("black"), #raw("white"), #raw("brown"), #raw("gray")}$;
- $cal(W)_"country" := {#raw("France"), #raw("Spain"), #raw("Italy"), #raw("Japan"), #raw("Mexico"), #raw("India"), #raw("Brazil"), #raw("Canada")}$;
- $cal(W)_"food" := {#raw("bread"), #raw("rice"), #raw("meat"), #raw("egg"), #raw("soup"), #raw("salt"), #raw("sugar"), #raw("corn")}$;
- $cal(W)_"vehicle" := {#raw("car"), #raw("bus"), #raw("train"), #raw("boat"), #raw("ship"), #raw("plane"), #raw("van"), #raw("tram")}$;
- $cal(W)_"profession" := {#raw("doctor"), #raw("teacher"), #raw("lawyer"), #raw("pilot"), #raw("driver"), #raw("engineer"), #raw("artist"), #raw("writer")}$;
- $cal(W)_"number" := {#raw("one"), #raw("two"), #raw("three"), #raw("four"), #raw("five"), #raw("six"), #raw("seven"), #raw("eight"), #raw("nine"), #raw("ten"), #raw("eleven"), #raw("twelve")}$.
Cada palabra de $cal(W)$ se elige de modo que, precedida de un espacio, corresponda a un solo token en los tokenizadores de los 7 modelos utilizados en este trabajo#footnote[Esto también se cumple para los modelos Llama 2 @touvron2023llama, Mistral 7B @jiang2023mistral, Mistral NeMo (#link("https://mistral.ai/news/mistral-nemo")[anuncio oficial]), Gemma 2 @gemma2024gemma2, OLMo 2 @olmo2024olmo, Pythia @biderman2023pythia, Phi-2 (#link("https://www.microsoft.com/en-us/research/blog/phi-2-the-surprising-power-of-small-language-models/")[anuncio oficial]), Falcon @almazrouei2023falcon y SmolLM2 @benallal2025smollm, por lo que los experimentos se pueden extender directamente a estos modelos.] para evitar problemas de subdivisión de palabras o agrupaciones no deseadas. En particular, cada lista va en la misma línea que `Context:`, para que todas las palabras de la lista vayan precedidas de un espacio, al igual que la respuesta después de `Answer:`.

=== Definición de las tareas <sec:task-definitions>

Se definen 6 tareas. Las 5 primeras tienen un parámetro $N$ que indica el largo de la lista, y la última, `text`, usa texto natural. En cada prompt se elige primero la pregunta, de manera uniforme entre las preguntas de la tarea, y luego la lista. Salvo en `fixed point`, las palabras de la lista son independientes y uniformes en $cal(W)$, condicionadas a cumplir los requisitos de cada tarea, a que la pregunta tenga una sola respuesta y a que esta aparezca una sola vez en la lista. En particular, las palabras se eligen con reemplazo, ya que $N$ puede superar las 60 palabras de $cal(W)$. Los siguientes ejemplos muestran la estructura de un bloque para cada tarea.

*`index`$(N)$, con $N in NN$.* La pregunta nombra una posición $n in [N]$, y la respuesta es la palabra $e_n$ en esa posición. La pregunta es "Which word is at position $n$?".
#prompt-box("Context: bird gray two Canada writer seven mouse Canada car blue artist gray\nQuestion: Which word is at position 5?\nAnswer:")
La respuesta es `writer`.

*`category`$(N)$, con $N in NN$.* La pregunta nombra una de las 7 categorías, $c$, y la lista tiene exactamente una palabra de $cal(W)_c$, que es la respuesta. La pregunta es "Which $c$ is in the context?".

*`last category`$(N)$, con $N >= 2$.* La pregunta nombra una de las 7 categorías, $c$, y la lista tiene exactamente 2 palabras de $cal(W)_c$, distintas entre sí. La respuesta es la segunda de ellas. La pregunta es "Which is the last $c$ in the context?".
#prompt-box("Context: salt bird car egg ship train Japan artist bear nine five ten\nQuestion: Which is the last food in the context?\nAnswer:")
La respuesta es `egg` (las comidas son `salt` y `egg`).

*`fixed point`$(N)$, con $N in [abs(cal(W)_"number")] without {2}$.* La lista contiene las palabras de los números del 1 al $N$, desordenadas según una permutación $pi$ de $[N]$ con exactamente un punto fijo, uniforme entre todas ellas (existe al menos una permutación de este tipo si y solo si $N != 2$). Más precisamente, $e_n$ es la palabra del número $pi(n)$ para $n in [N]$, y la respuesta es la palabra en la posición del único punto fijo de $pi$. La pregunta es "Which number equals its position?".
#prompt-box("Context: ten eight one four twelve three eleven two five seven nine six\nQuestion: Which number equals its position?\nAnswer:")
La respuesta es `four`.

*`successor`$(N)$, con $N >= 2$.* La pregunta nombra una palabra $e in cal(W)$, que aparece exactamente una vez en la lista y no en la última posición, y la respuesta es la palabra que la sigue. La pregunta es "Which word comes right after $e$?".
#prompt-box("Context: boat eleven train Italy salt eleven dog two four ten horse pilot\nQuestion: Which word comes right after horse?\nAnswer:")
La respuesta es `pilot`.

*`text`$(N)$.* Para medir el comportamiento de los cabezales en texto natural se usa una tarea sin respuesta. Aquí, cada prompt es un fragmento de $N$ tokens de un libro elegido al azar (sin repetir libros dentro de una tarea) del conjunto de prueba de PG-19 @rae2020compressive. El fragmento comienza al inicio de un párrafo, también elegido al azar. Este conjunto está formado por 100 libros de Project Gutenberg publicados antes de 1919, sin más procesamiento que quitar la licencia, con 69 mil palabras en promedio. El párrafo se elige entre los que dejan texto suficiente para $N$ tokens con los tokenizadores de ambas familias de modelos (@sec:models), de modo que todos los modelos ven el mismo fragmento, y los libros sin ningún párrafo así no se usan para ese largo. A diferencia de las demás tareas, el prompt no tiene bloques ni ejemplos resueltos, pues no hay una respuesta que el modelo deba generar.
#prompt-box("If James M. Goodhue could revisit the earth and make a tour among the\ndaily newspaper offices of St. Paul he would discover that wonderful\nstrides had been made in the method of producing a newspaper during\nthe latter half of the past century. Among the first things to attract")

=== Tipos de tarea <sec:task-types>

Un cabezal de atención elige a qué posición atender comparando sus logits, que dependen de la query y del símbolo y de la posición de cada key (@sec:attention). Esto motiva clasificar las tareas según qué información de las keys basta para encontrar la respuesta en la lista.

#definition[tipo de tarea][Si $cal(I) subset [T-1]$ es el conjunto de las $N$ posiciones del prompt que ocupa la lista de contexto (dejando fuera los ejemplos resueltos y la pregunta), se considera el conjunto de todas las funciones de logit $L : (cal(V) times {0, ..., T})^2 -> RR$, posiblemente distintas para cada pregunta, que, en todo prompt de la tarea, asignan el mayor logit de atención a la respuesta de la lista:
  $
    L(X_T, T, X_y, y) > L(X_T, T, X_j, j) quad "para todo" j in cal(I) without {y}.
  $
  Para $e in cal(W)$ y $j in cal(I)$, y permitiendo que $L_"p"$ y $L_"s"$ dependan de la pregunta y de $T$, la tarea se dirá
  - *posicional* si alguna de estas funciones es de la forma $L(X_T, T, e, j) = L_"p" (j)$, pero ninguna es de la forma $L(X_T, T, e, j) = L_"s" (e)$.
  - *simbólica* si alguna es de la forma $L_"s" (e)$, pero ninguna es de la forma $L_"p" (j)$.
  - *redundante* si alguna es de la forma $L_"p" (j)$ y alguna es de la forma $L_"s" (e)$.
  - *aditiva* si alguna es de la forma $L_"p" (j) + L_"s" (e)$, pero ninguna es de la forma $L_"p" (j)$ ni $L_"s" (e)$.
  - *de interacción* si existe al menos una función, pero ninguna es de la forma $L_"p" (j) + L_"s" (e)$.
  - *compuesta* si no existe ninguna función de logit que cumpla la desigualdad.] <def:task-type>

Notar que toda tarea es de exactamente uno de estos 6 tipos. Las tareas redundantes (e.g., si la respuesta es siempre la primera palabra de la lista y la única de una categoría) no se utilizan en este trabajo, ya que resolverlas no permite distinguir si un cabezal usa la posición o la palabra.

Para ver que hay tareas que no se pueden resolver con ninguna función, se puede considerar la tarea `successor`, donde la respuesta se reconoce por la palabra que la precede, a la cual $L(X_T, T, X_j, j)$ no tiene acceso. Aun así, un modelo es capaz de resolverla con 2 cabezales de capas distintas, como las induction heads @olsson2022context, donde el primer cabezal copia en cada posición información de la palabra anterior, y el segundo cabezal, en una capa posterior, atiende a la posición cuya palabra anterior es la que nombra la pregunta. Por lo tanto, la clasificación de la @def:task-type describe la tarea y no los cabezales con que un modelo la resuelve.

Por otro lado, una misma tarea se puede escribir de muchas formas. Se supone que, fijada la pregunta, el par $(T,X_T)$ es independiente del par formado por la lista y su respuesta, y que las posiciones de la lista quedan determinadas por la pregunta y $T$. Dado que la @def:task-type solo depende de la distribución conjunta de la lista, la pregunta y la posición de la respuesta en la lista (y no del resto del prompt), 2 tareas con el mismo $N$ se dirán *isomorfas* si una se obtiene de la otra renombrando las palabras y las preguntas. Más precisamente, 2 tareas son isomorfas si existen una biyección $kappa_cal(W)$ entre sus vocabularios y una biyección $kappa_cal(Q)$ entre sus conjuntos de preguntas tales que, al generar una lista $(e_1, ..., e_N)$, una pregunta $nu$ y la posición $n in [N]$ de la respuesta según la primera tarea, la lista $(kappa_cal(W) (e_1), ..., kappa_cal(W) (e_N))$, la pregunta $kappa_cal(Q) (nu)$ y la misma posición $n$ siguen la distribución de la segunda tarea. En particular, el prompt template (las palabras `Context:`, `Question:` y `Answer:`, la redacción de la pregunta, el orden de la lista y la pregunta, los separadores y los ejemplos resueltos) puede cambiar sin alterar la clase de isomorfismo.

A modo de ejemplo, se puede considerar el siguiente prompt de `category`$(12)$:
#prompt-box("Context: gray blue India Canada rice red bus green three teacher bear sugar\nQuestion: Which animal is in the context?\nAnswer:")
El siguiente bloque muestra una versión isomorfa del prompt anterior, en la que el prompt está en español, la pregunta se coloca antes de la lista, la lista está separada por comas y el prompt no tiene ejemplos resueltos#footnote[En este caso, $kappa_cal(W)$ traduce cada palabra (e.g., $kappa_cal(W) (#raw("bear")) = #raw("oso")$) y $kappa_cal(Q)$ traduce cada pregunta (e.g., lleva "Which animal is in the context?" a "¿Qué animal aparece en la lista?"). En ambos prompts, la respuesta está en la posición $n = 11$ de la lista.]:
#prompt-box("Pregunta: ¿Qué animal aparece en la lista?\nLista: gris, azul, India, Canadá, arroz, rojo, bus, verde, tres, profesor, oso, azúcar\nRespuesta:")
El siguiente resultado entrega las propiedades naturales que se esperan de las definiciones anteriores:
#proposition[tipos de las tareas][
  + Dos tareas isomorfas son del mismo tipo.
  + Para todo $N >= 4$ en que cada tarea está definida, `index` es posicional, `category` es simbólica, `last category` es aditiva, `fixed point` es de interacción y `successor` es compuesta.
] <prop:task-types>

En particular, ningún par de estas 5 tareas es isomorfo.

=== Respuesta y exactitud <sec:accuracy>

Dados un prompt $X$ de una tarea y la posición $y$ de su respuesta (@sec:tasks), la log-verosimilitud de la respuesta $X_y$ es
$
  ell(y | X) := log PP(X_y | X),
$
donde $PP(v | X)$ es la probabilidad que el modelo de lenguaje asigna a que $v in cal(V)$ sea el token siguiente al prompt $X$. Se dirá que el modelo *responde* $X$ si la respuesta es el token siguiente más probable. Finalmente, la *exactitud* de una tarea $D$ es la probabilidad de que el modelo responda un prompt de $D$,
$
  EE_((X, y) tilde p_D) [ind_(X_y = argmax_(v in cal(V)) PP(v | X))].
$

Un modelo puede responder un prompt sin encontrar la respuesta en la lista, nombrando una palabra plausible para la pregunta que resulta ser la correcta. Por esto, el *nivel de azar* de una tarea es la probabilidad de responder un prompt nombrando, de manera uniforme, una palabra compatible con su pregunta: una palabra de la categoría nombrada en `category` y en `last category`, es decir, $frac(1, 7) sum_c frac(1, abs(cal(W)_c))$ (pues la categoría es uniforme); una palabra de $cal(W)$ en `index` y en `successor`, es decir, $frac(1, abs(cal(W))) = frac(1, 60)$; y un número de la lista en `fixed point`, es decir, $frac(1, N)$. Una tarea se dirá *evaluada* para un modelo si su exactitud es al menos 3 veces su nivel de azar. Las ediciones de la @sec:causal y de la @sec:removal se miden solo en las tareas evaluadas y, dentro de cada una, solo en los prompts que el modelo intacto responde, pues son los que muestran el comportamiento que una edición puede dañar; con una exactitud muy superior al nivel de azar, pocos de ellos se responden por azar.

== Modelos y evaluación <sec:models>

En este trabajo se utilizan 7 modelos base (sin instruction fine-tuning), de 2 familias que usan RoPE, Qwen2.5 @qwen2024qwen25 y Llama 3 @grattafiori2024llama (@tab:models). Son familias que también estudian los trabajos previos sobre los que se construye este documento (@sec:prior-work), lo que permite comparar los resultados: #cite(<han2025computation>, form: "prose") usan modelos Llama 3, #cite(<barbero2025round>, form: "prose") usan Llama 3.1 8B además de Gemma 7B, #cite(<chen2024what>, form: "prose") incluyen Llama 3, y #cite(<urrutia2026decoupling>, form: "prose") usan las versiones instruct de Llama 3.2 (1B y 3B) y de Qwen2, la versión anterior a Qwen2.5. Ambas familias son Transformers causales con pre-LN y no incluyen normalización dentro de la atención ni después de ella. Además, ambas usan GQA#footnote[Dentro de cada capa se agrupan cabezales consecutivos y se comparten las proyecciones de key y de value. Esto permite reducir la memoria usada en KV caching y acelerar la generación.] @ainslie2023gqa.

#figure(
  ruled-table(
    ([*modelo*], [*parámetros*], [*capas*], [*cabezales (KV)*], [*planos*], [*contexto*]),
    columns: 6,
    align: (left, center, center, center, center, center),
    [`Qwen2.5-0.5B`], [0.49B], [24], [14 (2)], [32], [32K],
    [`Qwen2.5-1.5B`], [1.54B], [28], [12 (2)], [64], [32K],
    [`Qwen2.5-3B`], [3.09B], [36], [16 (2)], [64], [32K],
    [`Qwen2.5-7B`], [7.62B], [28], [28 (4)], [64], [128K],
    [`Llama-3.2-1B`], [1.24B], [16], [32 (8)], [32], [128K],
    [`Llama-3.2-3B`], [3.21B], [28], [24 (8)], [64], [128K],
    [`Llama-3.1-8B`], [8.03B], [32], [32 (8)], [64], [128K],
  ),
  caption: [Cantidad de parámetros, de capas y de cabezales de query por capa (entre paréntesis, la cantidad de grupos de GQA), número de planos $F = frac(d_h, 2)$ y largo de contexto que admite cada modelo según su reporte.],
) <tab:models>

Para cada prompt $X$ se considera como query su último token, cuya posición cumple el rol de $T$. Además, para una cantidad $Q(X)$ (escalar o vectorial) definida sobre un prompt $X$ y una tarea $D$, se define $Q(D)$ como la esperanza de esta cantidad sobre los prompts de $D$:
$
  Q(D) := EE_(X tilde p_D) [Q(X)].
$

Este tipo de esperanzas por lo general se estima mediante Monte Carlo, pues hay demasiados prompts posibles para recorrerlos todos. Salvo que se indique otra cantidad, se usan 128 prompts de cada tarea con $N = 12$, 64 de cada tarea con $N in {1024, 4096, 16384}$ y 64 de `text`$(N)$ en toda longitud. Además, para un conjunto finito de prompts $E$, la cantidad $Q(E)$ se define igual que antes, considerando $X tilde unif(E)$.

Sin embargo, para cantidades definidas como cocientes de varianzas de la forma $Q(X) = frac(Q_1(X), Q_2(X))$ (e.g., @def:behavior), la cantidad $Q(D)$ se define tomando la esperanza de ambos términos por separado:
$
  (frac(Q_1, Q_2))(D) := frac(EE_(X tilde p_D) [Q_1(X)], EE_(X tilde p_D) [Q_2(X)]).
$
Por ejemplo, $Q_1 (X)$ puede ser la varianza de una componente de los logits de un cabezal en el prompt $X$, y $Q_2 (X)$, la varianza total de esos logits. Ambas son números que se calculan dentro de cada prompt, y la esperanza se toma después, sobre los prompts. Si $Q_2 (X) > 0$ en todo prompt $X$ de $D$, entonces $Q_1 (X) = Q_2 (X) Q(X)$, y la definición anterior es un promedio ponderado de los cocientes de cada prompt:
$
  (frac(Q_1, Q_2))(D) = EE_(X tilde p_D) [frac(Q_2 (X), Q_2 (D)) Q(X)],
$
donde los pesos $frac(Q_2 (X), Q_2 (D))$ tienen media 1. De este modo, los prompts en que los logits varían más pesan más. En cambio, un prompt en que los logits casi no varían ($Q_2 (X) approx 0$) casi no influye en el resultado, lo cual es deseable, pues su cociente $Q(X)$, entre 2 números casi nulos, es inestable. En la media simple de los cocientes, $EE_(X tilde p_D) [Q(X)]$, ese prompt pesaría lo mismo que los demás.

Por otro lado, para medir la correlación entre los ordenamientos de 2 vectores se utilizará la *correlación de Spearman*. Dado $a in RR^N$, su *rango* es el vector $r(a) in RR^N$ que ordena los índices de $a$ según los valores de las coordenadas de $a$:
$
  r(a)_k := 1 + abs({l in [N] : a_l < a_k}) + frac(1, 2) abs({l in [N] without {k} : a_l = a_k}),
$
de modo que la coordenada de menor valor de $a$ tiene rango 1, mientras que la de mayor valor tiene rango $N$. En caso de empate, los índices empatados reciben el promedio de sus rangos#footnote[Por ejemplo, si $a = (5, 2, 7, 5, 5)$, entonces $r(a) = (3, 1, 5, 3, 3)$.]. Con esto, la correlación de Spearman entre $a, b in RR^N$ no constantes es la correlación de Pearson de sus rangos, es decir, con $k tilde unif([N])$,
$
  rho_"S" (a, b) := frac(Cov_k (r(a)_k, r(b)_k), sqrt(Var_k (r(a)_k)) sqrt(Var_k (r(b)_k))) in [-1, 1].
$

Por último, salvo que se diga lo contrario, cuando se agreguen estadísticos sobre los cabezales, se dejarán fuera los cabezales *sink*#footnote[Un cabezal sink es uno que concentra la mayor parte de su atención en el primer token. En este trabajo, un cabezal se considerará sink en un conjunto de prompts $D$ si $alpha^((T))_0 (D) > 0.8$, con $alpha^((T))_0$ la atención de la query en la posición $T$ sobre el primer token.] para tener un análisis más limpio. El conjunto de cabezales que no son sink para un conjunto de prompts $D$ se denotará por $cal(H)(D)$.

= Comportamiento posicional-simbólico <sec:behavior>

A lo largo de toda esta sección se fijarán un cabezal $h$ y un prompt $X$, y se llamará *entrada* a la secuencia de vectores $(x_0, ..., x_T) in (RR^(d_"model"))^(T+1)$ que recibe $h$ en ese prompt. Además, se considerará una función de logits de atención genérica, $L : (RR^(d_"model") times {0, ..., T})^2 -> RR$, y en la @sec:rope se estudiará el caso particular de RoPE.

De aquí en adelante, los índices $i, j in [T-1]$ se usarán para recorrer símbolos (e.g., el vector $x_i$ de la posición $i$ de la entrada) y posiciones (e.g., la posición $j$ dentro de la entrada $x_0, ..., x_T$). Además, vistos como variables aleatorias, se considerarán siempre independientes y uniformes en $[T-1]$, con $EE_i := EE_(i tilde unif([T-1]))$, $EE_j := EE_(j tilde unif([T-1]))$ y $EE_(i,j)$ la esperanza bajo la ley producto. Del mismo modo, la esperanza $EE_t$ sobre cualquier otro índice $t$ que recorra $[T-1]$ se tomará bajo la ley uniforme. De forma análoga, las varianzas $Var_i$, $Var_j$, $Var_(i,j)$ y las covarianzas $Cov_(i, j)$ se tomarán siempre bajo las mismas leyes.

== Trabajo previo <sec:prior-work>

En esta subsección se revisarán 4 trabajos sobre cómo los cabezales de atención usan la posición y el símbolo (contenido) de las keys. Los 4 trabajos estudian modelos con RoPE, que es la codificación posicional de la mayoría de los modelos abiertos actuales (e.g., Llama 3 @grattafiori2024llama, Qwen2.5 @qwen2024qwen25, Gemma @gemma2024gemma y Mistral @jiang2023mistral).

#cite(<urrutia2026decoupling>, form: "prose") y #cite(<han2025computation>, form: "prose") estudian el cambio de los logits $L(x_T, T, x_j, t)$ cuando cada símbolo $x_j$ se ubica en una posición $t$ distinta de la original, mientras que #cite(<barbero2025round>, form: "prose") y #cite(<chen2024what>, form: "prose") estudian el aporte de cada plano $f in [F]$ al logit $L_"RoPE" (x_i, i, x_j, j)$. De acuerdo a la @eq:rope-logit, este aporte es proporcional a $Re[q^f (x_i) overline(k^f (x_j)) e^(iu theta_f (i - j))]$. La @sec:decomposition propone un marco común para estos análisis.

=== Desviaciones de los logits observados <sec:prior-urrutia>

#cite(<urrutia2026decoupling>, form: "prose") llaman posicional a un cabezal cuyo logit en una posición no depende del símbolo que la ocupa, y simbólico a uno cuyo logit para un símbolo no depende de la posición en que está. De este modo, las siguientes diferencias de logits miden cuánto se aleja un cabezal de cada tipo.

#definition[cabezales posicionales y simbólicos][Para $i, j in [T-1]$, sean
  $
    d_"pos" (i,j) := L(x_T, T, x_i, j) - L(x_T, T, x_j, j), quad d_"sym" (i,j) := L(x_T, T, x_i, j) - L(x_T, T, x_i, i).
  $
  El cabezal se dice *posicional* (en el sentido de #cite(<urrutia2026decoupling>, form: "prose")) si $d_"pos" (i,j) = 0$ para todo $i,j in [T-1]$, y *simbólico* (en el mismo sentido) si $d_"sym" (i,j) = 0$ para todo $i,j in [T-1]$. Las desviaciones del cabezal son
  $
    D_"pos" := EE_(i,j) [d_"pos" (i,j)^2], quad D_"sym" := EE_(i,j) [d_"sym" (i,j)^2],
  $
  y el comportamiento normalizado del cabezal es $frac(D_"sym", D_"pos" + D_"sym") in [0, 1]$ cuando el denominador es no nulo.] <def:deviations>

El comportamiento normalizado permite resumir ambas desviaciones en un único número, y vale 1 si y solo si el cabezal es posicional ($D_"pos" = 0$), y 0 si y solo si es simbólico ($D_"sym" = 0$). Por otro lado, los autores prueban un *principio de exclusión*, el cual permite acotar la varianza de los logits observados:
$
  Var_t (L(x_T, T, x_t, t)) <= D_"pos" + D_"sym".
$ <eq:exclusion>
De este modo, un cabezal solo puede ser posicional y simbólico a la vez si $Var_t (L(x_T, T, x_t, t)) = 0$ (i.e., si su atención sobre las posiciones $[T-1]$ es uniforme). La siguiente proposición refina este principio con una cota superior más fina y una cota inferior.

#proposition[principio de exclusión fuerte][Para todo cabezal y toda entrada,
  $
    frac(1, 2) (sqrt(D_"pos") - sqrt(D_"sym"))^2 <= Var_t (L(x_T, T, x_t, t)) <= frac(1, 2) (sqrt(D_"pos") + sqrt(D_"sym"))^2 <= D_"pos" + D_"sym",
  $
  y la última desigualdad es una igualdad si y solo si $D_"pos" = D_"sym"$.] <prop:strong-exclusion>

La cota inferior indica que, mientras más distintas son las 2 desviaciones, más lejos está de ser uniforme la atención del cabezal sobre las posiciones $[T-1]$.

En modelos preentrenados, los autores observan que los cabezales de las primeras capas tienden a ser posicionales, y los de las últimas, simbólicos.

En la @sec:deviations se escriben estas desviaciones en términos de la descomposición propuesta (@prop:deviations-components) y se revisa cuándo ambas medidas coinciden.

=== Uso de las frecuencias <sec:prior-barbero>

#cite(<barbero2025round>, form: "prose") miden cuánto usa un cabezal cada plano mediante las normas medias de los vectores $q^f (x)$ y $k^f (x)$ sobre los tokens, ya que estas acotan su aporte, es decir,
$
  abs(Re[q^f (x_i) overline(k^f (x_j)) e^(iu theta_f (i - j))]) <= abs(q^f (x_i)) abs(k^f (x_j)).
$
En Gemma 7B @gemma2024gemma, observan que la norma se concentra en los planos lentos (y conjeturan que son canales semánticos), mientras que los cabezales posicionales usan los planos rápidos. Además, prueban 2 resultados teóricos:

- *RoPE no favorece las distancias cortas.* Una motivación original de RoPE @su2021roformer se basa en el argumento de que los logits decaen con la distancia, lo cual ocurre si la query y la key están alineadas (e.g., si son iguales). Sin embargo, esto no es cierto en general. En efecto, si $q(x_i), k(x_j) tilde cal(N)(0, I_(d_h))$ son independientes, entonces, para todo $i$ y $j$,
  $
    EE[L_"RoPE" (x_i, i, x_j, j)] = 0.
  $

- *Un solo plano no permite atender a un símbolo específico en contextos largos.* Un cabezal que busca un símbolo $x_n$ (e.g., el nombre por el que se pregunta) debería atenderlo sin importar en qué lugar del contexto aparezca. Los autores prueban que un cabezal con un solo plano que rota no puede hacerlo. Más precisamente, sean $F = 1$, $theta_1 in (0, pi)$, $q(x_i) != 0$ y keys no nulas en las posiciones $[i-1]$. Si $i$ es suficientemente grande, para cada $n in [i-1]$ hay una forma de reordenar los símbolos del contexto, es decir, una permutación $pi$ de $[i-1]$ que ubica a cada $x_j$ en la posición $pi(j)$, en la que otro símbolo recibe un logit mayor que $x_n$:
  $
    L_"RoPE" (x_i, i, x_n, pi(n)) < max_(j in [i-1] without {n}) L_"RoPE" (x_i, i, x_j, pi(j)).
  $
  En ese orden, la atención sobre $x_n$ es menor que $frac(1, 2)$, aunque en el orden original sea cercana a 1. Esto se debe a que, al rotar, el signo del logit de un símbolo cambia con la distancia, por lo que basta llevar $x_n$ a una posición donde su logit sea negativo, y otro símbolo a una donde el suyo sea positivo. En un plano de frecuencia $theta_f$, el signo se invierte aproximadamente cada $frac(pi, theta_f)$ posiciones, así que un plano lento resiste contextos más largos, pero no arbitrariamente largos.

Este último resultado motiva *p-RoPE*. Los planos lentos parecen usarse para reconocer símbolos, y para eso la rotación no ayuda y, en contextos largos, perjudica. En cambio, sin rotación el logit de un símbolo es el mismo en toda posición, así que si $x_n$ recibe el mayor logit en un orden, lo recibe en todos. Por esto, p-RoPE conserva la rotación en la fracción $p in [0, 1]$ de los planos más rápidos, que son los que distinguen posiciones, y la quita en el resto#footnote[Los casos extremos son NoPE en $p = 0$ y RoPE en $p = 1$.]:
$
  L_"p-RoPE" (x_i, i, x_j, j) := frac(1, sqrt(d_h)) (sum_(f=1)^floor(p F) Re[q^f (x_i) overline(k^f (x_j)) e^(iu theta_f (i - j))] + sum_(f=floor(p F) + 1)^F Re[q^f (x_i) overline(k^f (x_j))]).
$

La @sec:plane-components acota cuánta posición puede llevar un plano según su frecuencia y sus keys, lo que explica que los cabezales posicionales usen los planos rápidos, y muestra que un decaimiento promedio exige keys de media no nula. La @sec:context-length formaliza la conjetura sobre los planos lentos, y la @sec:unrotated-planes calcula el costo exacto de quitar la rotación de un conjunto de planos, lo que incluye a p-RoPE como caso particular.

=== Ajuste aditivo de los logits <sec:prior-han>

#cite(<han2025computation>, form: "prose") fijan la query en la posición $T$, evalúan la key de cada símbolo $x_j$ a cada distancia $d$ de la query, y aproximan los logits por la suma de un término de distancia y otro de contenido:
$
  W_(d j) := L(x_T, T, x_j, T - d) approx a_d + b_j, quad d, j in {0, ..., T}.
$
Los vectores $a, b in RR^(T+1)$ resuelven el problema de mínimos cuadrados
$
  min_(a, b in RR^(T+1)) sum_(d=0)^T sum_(j=0)^T (W_(d j) - a_d - b_j)^2.
$

En los modelos que estudian (Llama 3.2), observan que la correlación entre el ajuste y los logits es de 0.947 en promedio sobre las capas. Para explicar esta correlación, estudian el aporte de cada plano, cuyo tamaño está limitado por el producto de normas $abs(q^f (x_T)) abs(k^f (x_j))$ (@sec:prior-barbero). Observan que este producto es mucho mayor en unos pocos planos lentos, que por lo tanto dominan el logit, y que en ellos las keys de los distintos símbolos son casi iguales (i.e., cercanas a su media $tilde(k)^f := EE_j [k^f (x_j)]$). De este modo, al separar cada key en su media y su desviación, $k^f (x_j) = tilde(k)^f + (k^f (x_j) - tilde(k)^f)$, el aporte del plano a distancia $d$ se descompone como
$
  underbrace(Re[q^f (x_T) overline(tilde(k)^f) e^(iu theta_f d)], "dependiente de la distancia") + underbrace(Re[q^f (x_T) overline((k^f (x_j) - tilde(k)^f))], "dependiente del símbolo")
  + underbrace(Re[q^f (x_T) overline((k^f (x_j) - tilde(k)^f)) (e^(iu theta_f d) - 1)], "residuo"),
$
donde el residuo es pequeño si la desviación de la key respecto de su media o el ángulo $theta_f d$ son pequeños. Con esta descomposición explican 2 propiedades de los modelos:

- *Tolerancia a perturbaciones de la posición.* Los modelos casi no pierden exactitud si una fracción pequeña de los tokens se cambia de lugar con otros cercanos, o si se altera el índice de posición con que se rotan sus keys.
- *Generalización a contextos largos.* Los modelos funcionan en contextos más largos que los del entrenamiento si las distancias se modifican para no superar las vistas durante el entrenamiento (sin esta modificación, los modelos no generalizan bien).

Además, muestran que, con suficientes planos, RoPE puede aproximar cualquier función de logit:

#proposition[aproximación de logits, #cite(<han2025computation>, form: "prose")][Sean $cal(Z) subset RR^(d_"model")$ compacto y $L^star : cal(Z) times {0, ..., T} times cal(Z) -> RR$ una función continua de la query, la distancia y la key. Entonces, para todo $delta > 0$ existen una dimensión $d_h = 2F$, frecuencias $theta_1, ..., theta_F$ y funciones $q, k : cal(Z) -> RR^(d_h)$ tales que, para todo $x, y in cal(Z)$ y $d in {0, ..., T}$,
  $
    abs(frac(1, sqrt(d_h)) sum_(f=1)^F Re[q^f (x) overline(k^f (y)) e^(iu theta_f d)] - L^star (x, d, y)) < delta.
  $] <prop:han-approximation>

Notar que $q$ y $k$ son aquí funciones cualesquiera, no necesariamente lineales.

La @sec:deviations muestra que el ajuste es realmente una proyección ortogonal, y que su correlación depende solo de la fracción de interacción (@cor:additive-fit-correlation). La @sec:plane-components entrega una separación análoga de cada plano, formada por 3 términos ortogonales. Por último, la @prop:harmonic-rope es una versión de la @prop:han-approximation para una query fija y keys que, como allí, son funciones cualesquiera del símbolo, en la que la igualdad es exacta, no se requiere continuidad y el número de planos necesarios es explícito.

=== Ángulo entre las filas de las matrices de proyección <sec:prior-chen>

#cite(<chen2024what>, form: "prose") escriben el aporte de cada plano en forma polar,
$
  abs(q^f (x_i)) abs(k^f (x_j)) cos(arg q^f (x_i) - arg k^f (x_j) + theta_f (i - j)),
$
y estudian cuándo las direcciones $arg q^f (x_i)$ y $arg k^f (x_j)$ dependen del input. Para esto miden, en cada plano $f in [F]$, el coseno del ángulo entre las 2 filas de $W_K$ que lo forman (y lo mismo para $W_Q$). Si las filas son colineales (coseno $plus.minus 1$), la key recorre una recta, $k^f (x) = a_K (x) v_K^f$, con $v_K^f in CC$ independiente del input y $a_K (x) in RR$ lineal en $x$ (en particular, su dirección es la misma para todo $x$, salvo el signo). Si esto ocurre también en la query, $q^f (x) = a_Q (x) v_Q^f$, el aporte del plano es
$
  a_Q (x_i) a_K (x_j) abs(v_Q^f) abs(v_K^f) cos(arg v_Q^f - arg v_K^f + theta_f (i - j)),
$
donde el input solo fija la escala y el signo. Si $a_Q (x_i) a_K (x_j) > 0$ y $theta_f > 0$, el máximo de esta cantidad se alcanza en la distancia $i - j = frac(arg v_K^f - arg v_Q^f, theta_f)$ (módulo $frac(2 pi, theta_f)$), la cual depende únicamente de los pesos. Luego:

- *Filas casi colineales.* El plano favorece ciertas distancias, casi sin importar el símbolo, lo que corresponde a un comportamiento de tipo posicional. Los autores lo asocian a información sintáctica básica y observan que, en la primera capa, los cabezales con mayor coseno medio (en valor absoluto) atienden sobre todo a preposiciones, artículos y tokens especiales.
- *Filas casi ortogonales.* La dirección de la key depende del símbolo, y con ella la distancia favorecida, de modo que el plano puede distinguir símbolos (comportamiento de tipo simbólico). Los autores lo asocian a información semántica, y observan que los cabezales con menor coseno medio atienden a todos los tokens de la frase.

En los modelos que estudian, el coseno medio (en valor absoluto) es mayor en las primeras capas (típicamente las 3 primeras), luego cae a un valor muy bajo y solo sube levemente en la última capa, lo cual es coherente con lo observado por #cite(<urrutia2026decoupling>, form: "prose") (@sec:prior-urrutia). Por último, los autores observan que el fine-tuning cambia sobre todo los planos de filas casi ortogonales, y proponen _Angle-based Weight Masking_ (AWM), que entrena solo las filas de $W_Q$ y $W_K$ cuyo coseno es, en valor absoluto, menor que un umbral, y congela las demás.

La @sec:plane-components da la forma exacta del aporte de un plano con filas colineales (@cor:collinear-factors) y muestra que la colinealidad no basta para que el plano sea posicional.

=== Otras descomposiciones y partial RoPE <sec:prior-other>

Otros trabajos separan la posición del contenido en objetos distintos de la matriz contrafactual. #cite(<song2026uncovering>, form: "prose") descomponen los hidden states, en lugar de los logits, en una media por posición, una por contexto y un residuo, lo que captura la posición guardada en los embeddings y no la que agrega la rotación. #cite(<gu2026deconstructing>, form: "prose") expanden los logits suponiendo que cada embedding es la suma de ambas partes, y #cite(<bento2026geometric>, form: "prose") separa la parte rotada del logit de la que no rota y obtiene un ratio por cabezal solo a partir de los pesos. Hasta donde se sabe, la descomposición de la @sec:decomposition es la primera descomposición exacta de los logits de una query que conserva la interacción como componente, tiene forma cerrada en cada plano de RoPE y entrega el costo de quitar la rotación.

Por otro lado, las arquitecturas entrenadas desde cero fijan de antemano dónde rotar. #cite(<khan2026fractional>, form: "prose") observan que basta rotar cerca del 10% de las dimensiones, y #cite(<liu2026where>, form: "prose") reemplazan la rotación de cada capa por la identidad para decidir cómo repartir la rotación de un modelo nuevo. Las reglas para modelos preentrenados se revisan en la @sec:plane-selection.

== Descomposición de la matriz contrafactual <sec:decomposition>

De aquí en adelante, salvo que se indique lo contrario, la query se fijará en la última posición, $T$, que es la que utiliza el modelo para generar el siguiente token. Por simplicidad, se denotará $q := q(x_T)$ y, en RoPE, $q^f := q^f (x_T)$ para cada plano $f in [F]$. Además, $lambda_t := L(x_T, T, x_t, t)$ representará el logit que recibe el vector $x_t$ en la posición $t in {0, ..., T}$, de modo que el vector de atención es $alpha := alpha^((T)) = softmax(lambda_0, ..., lambda_T) in Delta^(T+1)$. Por otro lado, el *contexto* de la query corresponderá a las keys en las posiciones $[T-1]$, por lo que se omiten la posición $0$ (primer token, usualmente $"<BOS>"$) y la posición $T$ (token de la query). La posición $T$ se omite siguiendo a #cite(<urrutia2026decoupling>, form: "prose") (@sec:prior-urrutia), que solo comparan las keys anteriores a la query, mientras que la posición $0$ se omite porque el primer token suele concentrar mucha atención sin importar su símbolo (cabezales sink, @sec:models), lo que dominaría las comparaciones entre los demás tokens#footnote[#cite(<urrutia2026decoupling>, form: "prose") no excluyen el primer token, y #cite(<han2025computation>, form: "prose") incluyen en su ajuste tanto el primer token como el de la query.].

=== Matriz contrafactual <sec:matrix>

La siguiente definición será la base sobre la que se construirá todo el marco teórico propuesto.

#definition[matriz contrafactual de logits][La *matriz contrafactual (de logits)* del cabezal $h$ sobre la entrada es la matriz $A in cal(M)_(T-1)(RR)$ de entradas
  $
    A_(i j) := L(x_T, T, x_i, j), quad i, j in [T-1].
  $
  Es decir, cada entrada representa el logit de atención que recibiría el símbolo $x_i in RR^(d_"model")$ si estuviera en la posición $j in [T-1]$.] <def:counterfactual-matrix>

Notar que la diagonal de la matriz contrafactual, $lambda_t = A_(t t)$ para $t in [T-1]$, contiene los logits reales que utiliza el modelo en entrenamiento e inferencia.

Notar que la matriz contrafactual cambia solo la posición explícita que la codificación posicional agrega en el logit (en RoPE, la rotación), con los vectores $x_0, ..., x_T$ fijos. Estos vectores ya llevan posición y contexto de las capas anteriores (@sec:tasks), así que $A_(i j)$ no es el logit que se obtendría al mover el token $X_i$ a la posición $j$ del prompt y volver a ejecutar el modelo. Por lo tanto, en lo que sigue, «simbólico» significa que depende de la representación fija $x_i$ del token, que puede incluir esa posición implícita, y no se refiere a un razonamiento simbólico.

Una matriz contrafactual se puede descomponer en 4 términos naturales:

#definition[componentes de la matriz contrafactual][Dada una matriz contrafactual $A in cal(M)_(T-1)(RR)$, se definen 4 cantidades asociadas. Para todo $i,j in [T-1]$:
  - Componente *constante*: $mu := EE_(i,j) [A_(i j)]$.
  - Componente *posicional*: $p_j := EE_i [A_(i j)] - mu$, para $j in [T-1]$.
  - Componente *simbólica*: $s_i := EE_j [A_(i j)] - mu$, para $i in [T-1]$.
  - Componente *de interacción*: $epsilon_(i j) := A_(i j) - mu - p_j - s_i$, para $i,j in [T-1]$.
  Por construcción, estas componentes forman una descomposición aditiva de $A$:
  $
    A_(i j) = mu + p_j + s_i + epsilon_(i j).
  $] <def:components>

Esta descomposición es el análisis de varianza de 2 factores @scheffe1959analysis, con una observación por celda, donde $p$ y $s$ son los efectos principales de la posición y del símbolo, y $epsilon$ es su interacción. En este trabajo se denominará *PSI* (posicional, simbólica e interacción). Lo propio de este trabajo no es la descomposición, sino su uso como un objeto común para las medidas de los trabajos previos (@sec:deviations y @sec:plane-components), sus formas cerradas bajo RoPE (@sec:rope) y la predicción del costo de quitar la rotación (@sec:removal).

En lo que sigue de esta sección, se asumirá siempre que $A in cal(M)_(T-1)(RR)$ es la matriz contrafactual del cabezal $h$ sobre la entrada $(x_0, ..., x_T) in (RR^(d_"model"))^(T+1)$, con componentes $mu in RR$, $p, s in RR^(T-1)$ y $epsilon in cal(M)_(T-1)(RR)$.

La @fig:decomposition muestra la descomposición de una matriz contrafactual sintética. Notar que la componente posicional es la media de cada columna, mientras que la componente simbólica es la media de cada fila, ambas centradas al restarles $mu in RR$. La interacción es el residuo de esta descomposición posicional-simbólica, y su interpretación se revisa en la @prop:interaction-readings.

#figure(
  image("/docs/figures/overview.pdf"),
  caption: [Descomposición de una matriz contrafactual sintética para $T - 1 = 10$. (a) La matriz $A$, con su diagonal marcada. (b) Sus 4 componentes (el rojo indica cantidades positivas y el azul, cantidades negativas).],
) <fig:decomposition>

Un cabezal se dirá *posicional puro* si $s = 0$ y $epsilon = 0$, *simbólico puro* si $p = 0$ y $epsilon = 0$, *de interacción pura* si $p = s = 0$ y *aditivo* si $epsilon = 0$. Así, la función de logit de un cabezal posicional puro depende solo de la posición $j in [T-1]$ de cada key $x_j in RR^(d_"model")$ (y no de su contenido), mientras que la de un cabezal simbólico puro depende solo del contenido de las keys, independientemente de su posición.

Por otro lado, en el vector de atención $alpha = softmax(lambda_0, ..., lambda_T) in Delta^(T+1)$, las cantidades $lambda_0, lambda_T in RR$ son los logits de la posición 0 y de la propia query, mientras que en el contexto se tiene que $lambda_t = mu + p_t + s_t + epsilon_(t t)$. Luego, para $t in [T-1]$:
$
  alpha_t = frac(e^mu, sum_(n=0)^T e^(lambda_n)) dot e^(p_t) e^(s_t) e^(epsilon_(t t)).
$ <eq:attention-factors>
Notar que el primer factor no depende de $t$, y es el único lugar en que intervienen $mu$, $lambda_0$ y $lambda_T$, mientras que los otros 3 factores fijan cómo se reparte la atención entre las posiciones del contexto. En particular, en un cabezal aditivo, la atención dentro del contexto es proporcional a $softmax(p)_t dot softmax(s)_t$, lo cual puede interpretarse como un producto de expertos @hinton2002training, donde una posición recibe atención solo si los 2 expertos se la dan, y cualquiera de los expertos puede vetarla#footnote[A diferencia de una mixtura $beta softmax(p) + (1 - beta) softmax(s)$ para $beta in (0, 1)$.]. Además, quitar una componente le deja toda la decisión a un solo experto, que es lo que hacen las ediciones de la @sec:causal.

La siguiente proposición indica que se puede obtener la varianza de la matriz contrafactual a partir de las varianzas de sus componentes:

#proposition[descomposición en varianzas][
  + *Medias nulas.* $EE_j [p_j] = EE_i [s_i] = 0$. Además, $EE_i [epsilon_(i j)] = 0$ para todo $j in [T-1]$ y $EE_j [epsilon_(i j)] = 0$ para todo $i in [T-1]$.
  + *Ortogonalidad.* Como variables aleatorias de $(i, j)$, $p_j$, $s_i$ y $epsilon_(i j)$ no están correlacionadas dos a dos. En particular,
    $
      Var_(i,j) (A_(i j)) = Var_j (p_j) + Var_i (s_i) + Var_(i,j) (epsilon_(i j)).
    $
  + *Casos puros.* El cabezal es posicional puro si y solo si todas las columnas de $A$ son constantes. De manera dual, el cabezal es simbólico puro si y solo si todas sus filas son constantes.
] <prop:variance-decomposition>

En el caso de los mecanismos de codificación aditiva (@sec:attention), se tiene el siguiente resultado:

#proposition[codificaciones aditivas][Si existen funciones $L_"p" : [T-1] -> RR$ y $L_"s" : RR^(d_"model") -> RR$ tales que $L(x_T, T, x, j) = L_"p" (j) + L_"s" (x)$ para todo símbolo $x in RR^(d_"model")$ y toda posición $j in [T-1]$, entonces el cabezal es aditivo. En este caso, para todo $i, j in [T-1]$:
  $
    mu = EE_t [L_"p" (t)] + EE_t [L_"s" (x_t)], quad p_j = L_"p" (j) - EE_t [L_"p" (t)], quad s_i = L_"s" (x_i) - EE_t [L_"s" (x_t)], quad epsilon_(i j) = 0.
  $] <prop:additive-encodings>

En particular, se pueden obtener las componentes de las codificaciones aditivas de la @sec:attention.

#corollary[componentes de NoPE, ALiBi y T5][Sea $tilde(k) := EE_t [k(x_t)] in RR^(d_h)$ la media de las keys del contexto. Los cabezales con NoPE, ALiBi y T5 son aditivos y, para todo $i, j in [T-1]$, sus componentes posicional y simbólica son:
  $
    "NoPE:" quad & p_j = 0, quad && s_i = frac(1, sqrt(d_h)) inner(q, k(x_i) - tilde(k)), \
    "ALiBi:" quad & p_j = m_h (j - frac(T, 2)), quad && s_i = frac(1, sqrt(d_h)) inner(q, k(x_i) - tilde(k)), \
    "T5:" quad & p_j = r_(I(T - j)) - EE_t [r_(I(t))], quad && s_i = inner(q, k(x_i) - tilde(k)).
  $] <cor:additive-components>

Así, NoPE no tiene componente posicional, la componente posicional de ALiBi crece linealmente con la posición y es la misma en todo contexto del mismo largo, y la de T5 también depende solo del largo, con una forma aprendida.

En consecuencia, para que haya interacción, la función de logits debe combinar el símbolo y la posición de un modo más complejo que una suma. Esto motivará el estudio de la matriz contrafactual para RoPE en la @sec:rope.

=== Componente de interacción <sec:interaction>

En este apartado se entregarán 2 interpretaciones independientes de la componente de interacción de una matriz contrafactual, y se verá que esta componente puede afectar de manera considerable el patrón de atención, incluso cuando su varianza es despreciable.

#proposition[lecturas de la interacción][
  + *Perfiles.* Se define el *perfil posicional*#footnote[Dado un símbolo, su perfil posicional indica la preferencia por colocar el símbolo en una posición determinada con respecto a las otras posiciones dentro de la secuencia. El perfil simbólico se interpreta de manera dual.] del símbolo $x_i in RR^(d_"model")$, $i in [T-1]$, y el *perfil simbólico* de la posición $j in [T-1]$ como los vectores $p^((i)), s^((j)) in RR^(T-1)$, cuyas coordenadas están dadas por la fila $i$ y la columna $j$ de $A$, respectivamente, centradas:
    $
      p_j^((i)) := A_(i j) - EE_t [A_(i t)], quad s_i^((j)) := A_(i j) - EE_t [A_(t j)].
    $
    Entonces, $epsilon_(i j) = p_j^((i)) - p_j = s_i^((j)) - s_i$ y la varianza de la interacción es la varianza media de los perfiles entre símbolos o entre posiciones:
    $
      Var_(i,j) (epsilon_(i j)) = EE_j [Var_i (p_j^((i)))] = EE_i [Var_j (s_i^((j)))].
    $

    En particular, el cabezal es aditivo si y solo si todos los símbolos tienen el mismo perfil posicional, lo cual ocurre si y solo si todas las posiciones tienen el mismo perfil simbólico.
  + *Contraste.* Sean $i_1, i_2, j_1, j_2$ independientes y uniformes en $[T-1]$, y sea
    $
      xi := (A_(i_1 j_2) - A_(i_1 j_1)) - (A_(i_2 j_2) - A_(i_2 j_1)),
    $
    que indica cuánto más gana en logit el símbolo $i_1$ que el símbolo $i_2$ al pasar de la posición $j_1$ a la posición $j_2$. Entonces, $xi = (epsilon_(i_1 j_2) - epsilon_(i_1 j_1)) - (epsilon_(i_2 j_2) - epsilon_(i_2 j_1))$ y $Var_(i_1, i_2, j_1, j_2) (xi) = 4 Var_(i,j) (epsilon_(i j))$.
] <prop:interaction-readings>

La @fig:profiles ilustra ambas lecturas de la @prop:interaction-readings.

#figure(
  image("/docs/figures/profiles.pdf"),
  caption: [La @prop:interaction-readings en 2 matrices sintéticas (aditiva en (a) y con interacción en (b)) para $T - 1 = 6$. Sobre cada matriz, los puntos son los perfiles posicionales (en gris, el perfil $p_j^((i))$ de cada símbolo y, en negro, el de la fila $i$ marcada) y las líneas horizontales son sus valores medios, $p_j$. A la derecha, los puntos son los perfiles simbólicos y las líneas verticales son sus valores medios, $s_i$. En (a) todos los perfiles coinciden con la media, mientras que en (b) difieren, y $epsilon_(i j)$ es la diferencia entre cada perfil y la media respectiva. (c) $xi$ en la matriz de (b) para 4 índices elegidos, con el signo con que aparece cada entrada.],
) <fig:profiles>

Por otro lado, si bien la interacción solo interviene en la atención a través de su diagonal $epsilon_(t t) in RR$ (@eq:attention-factors), una interacción pequeña en varianza puede cambiar de manera considerable el patrón de atención. El siguiente resultado muestra un caso extremo de esto.

#proposition[interacción pequeña en varianza][Para todo $T in NN$ lo suficientemente grande existe una matriz $A in cal(M)_(T-1)(RR)$, dependiente de $T$, cuyas componentes cumplen $norm(p)_infinity, norm(s)_infinity <= 1$ y
  $
    frac(Var_(i,j) (epsilon_(i j)), Var_(i,j) (A_(i j))) -> 0 quad "cuando" T -> infinity,
  $
  con la siguiente propiedad:

  Si $lambda_t = A_(t t)$, $t in [T-1]$, son los logits de la query en el contexto y $lambda_0, lambda_T in RR$ los logits de las posiciones 0 y $T$, ambos acotados por una constante independiente de $T$, entonces, para $alpha := softmax(lambda_0, ..., lambda_T)$:
  - $alpha_1 -> 1$ cuando $T -> infinity$.
  - Si cada $lambda_t$ se reemplaza por $lambda_t - epsilon_(t t)$ (sin cambiar $lambda_0$ ni $lambda_T$), entonces $norm(alpha)_infinity -> 0$ cuando $T -> infinity$.
] <prop:small-interaction>

Es decir, se pueden construir matrices donde la componente de interacción es muy pequeña en varianza con respecto a la varianza total, y, aun así, eliminar esta interacción puede transformar un vector de atención casi determinístico en un vector que reparte la atención de manera prácticamente uniforme.

== Ratios posicionales y simbólicos <sec:ratios>

La @prop:variance-decomposition motiva definir comportamientos posicionales y simbólicos de un cabezal a partir de las varianzas de las componentes de su matriz contrafactual.

#definition[comportamiento y ratios][Dada una matriz contrafactual $A in cal(M)_(T-1)(RR)$ no constante asociada a un cabezal $h$, el *comportamiento* del cabezal es el vector de probabilidad
  $
    b_h := frac((Var_j (p_j), Var_i (s_i), Var_(i,j) (epsilon_(i j))), Var_(i,j) (A_(i j))) in Delta^3,
  $

  y su *ratio posicional* y su *ratio simbólico* son, respectivamente,
  $
    P_h := frac(Var_j (p_j) + Var_(i,j) (epsilon_(i j)), (Var_j (p_j) + Var_(i,j) (epsilon_(i j))) + (Var_i (s_i) + Var_(i,j) (epsilon_(i j)))), quad S_h := frac(Var_i (s_i) + Var_(i,j) (epsilon_(i j)), (Var_j (p_j) + Var_(i,j) (epsilon_(i j))) + (Var_i (s_i) + Var_(i,j) (epsilon_(i j)))).
  $] <def:behavior>

Notar que los denominadores de $P_h,S_h in [0,1]$ son iguales a $Var_(i,j) (A_(i j)) + Var_(i,j) (epsilon_(i j))$, que se anula si y solo si $Var_(i,j) (A_(i j)) = 0$, pues $Var_(i,j) (epsilon_(i j)) <= Var_(i,j) (A_(i j))$. Por eso, $b_h$, $P_h$ y $S_h$ se definen solo si $A$ no es constante. Además, se incluye el término de interacción en ambas definiciones, ya que la interacción depende tanto de la posición como del símbolo.

Por otro lado, notar que los comportamientos de los cabezales puros corresponden a vértices de $Delta^3$, donde un cabezal posicional puro tiene $P_h = 1$, mientras que un cabezal simbólico puro tiene $S_h = 1$. En cambio, un cabezal de interacción pura tiene $P_h = S_h = frac(1, 2)$, al igual que un cabezal aditivo con $Var_j (p_j) = Var_i (s_i)$, de modo que $P_h$ no distingue ambos casos y se reporta junto a $b_h$, que sí los separa. Además, dado que $P_h + S_h = 1$, es suficiente estudiar uno de los ratios (e.g., el posicional).

En la práctica, el cabezal se dirá *posicional* si $P_h > 0.8$, *simbólico* si $P_h < 0.2$ y *mixto* en otro caso#footnote[Esta elección es arbitraria y, como se verá en la @sec:consistency, no existe una elección natural para estos umbrales, ya que, en la práctica, $P_h$ y $S_h$ toman valores en todo el intervalo $[0,1]$.].

Por otro lado, para una tarea $D$, el comportamiento y los ratios de un cabezal#footnote[Recordar que cada prompt define una matriz contrafactual distinta, por lo que su descomposición depende del input.] se calculan siguiendo la convención indicada en la @sec:models, como cocientes de medias sobre los prompts y no como medias de los cocientes:
$
  b_h (D) = frac((Var_j (p_j), Var_i (s_i), Var_(i,j) (epsilon_(i j)))(D), Var_(i,j) (A_(i j))(D)), quad P_h (D) = frac((Var_j (p_j) + Var_(i,j) (epsilon_(i j)))(D), (Var_(i,j) (A_(i j)) + Var_(i,j) (epsilon_(i j)))(D)).
$
Dado que $Var_(i,j) (A_(i j)) = Var_j (p_j) + Var_i (s_i) + Var_(i,j) (epsilon_(i j))$ en cada prompt, y por la linealidad de la esperanza, se sigue teniendo que $b_h (D) in Delta^3$. Además, definiendo $S_h (D)$ de forma análoga, también se sigue cumpliendo que $P_h (D) + S_h (D) = 1$. Estas cantidades se definen si $Var_(i,j) (A_(i j))(D) > 0$, es decir, si $A$ no es constante en algún prompt de $D$. Las mediciones no tratan aparte el caso contrario, que no se presenta en los cabezales medidos.

El orden de los cabezales depende poco de haber dejado fuera del contexto las posiciones 0 y $T$: si $P_h (D)$ se calcula con la matriz contrafactual sobre $\{0, ..., T\}$ en lugar de $[T-1]$, la correlación $rho_"S"$ entre ambos ratios, sobre $cal(H)(D)$, es de al menos 0.97 en los 7 modelos y en todas las tareas.

#figure(
  image("/experiments/01_measure/figures/simplex_suite.pdf"),
  caption: [Comportamiento $b_h (D)$ de los cabezales no sink de `Qwen2.5-7B` (un punto por cabezal) en las 6 tareas de la @sec:task-definitions, con listas de $N = 12$ palabras en las 5 primeras y fragmentos de $N = 1024$ tokens en `text`. El color es la profundidad relativa de la capa y la línea discontinua indica $P_h = S_h = frac(1, 2)$.],
) <fig:simplex>

La @fig:simplex muestra el comportamiento de los cabezales de un modelo en las tareas definidas en la @sec:task-definitions. Notar que casi todos los cabezales quedan cerca de la arista posicional-simbólica y se distribuyen a lo largo de ella. Además, se observa que, en `text`$(1024)$, los cabezales de las primeras capas tienden a un comportamiento más posicional, mientras que los de las últimas capas tienden a uno más simbólico. En las 5 tareas de lista esta tendencia es débil. Esto es coherente con lo observado por #cite(<urrutia2026decoupling>, form: "prose"), lo cual se explica en la @sec:deviations, donde se relacionan ambas nociones de comportamiento.

En los 7 modelos de la @sec:models y las 6 tareas de la @sec:task-definitions, en todos los largos $N$ medidos, la mediana de la fracción de interacción, $med_(h in cal(H)(D)) b_h (D)_3$, está entre 0.013 y 0.087, y a lo más un 0.4% de los cabezales supera el valor 0.2, por lo que prácticamente todos los cabezales exhiben un comportamiento posicional o simbólico (i.e., la mayoría de los cabezales entrenados son casi aditivos, en el sentido de que su interacción tiene poca varianza bajo la ley uniforme de $(i, j)$). Sin embargo, la fracción de interacción solo mide cuánto se aleja una matriz contrafactual de la matriz aditiva más cercana (@sec:metric) y no cuánto influye la interacción en el vector de atención (@prop:small-interaction). Así, la baja interacción explica que coincidan las medidas de un cabezal completo (@sec:deviations), pero no implica que toda interacción sea despreciable en la atención o en la pérdida.

=== Propiedades métricas <sec:metric>

El siguiente resultado muestra que los ratios $P_h$ y $S_h$ están relacionados con distancias a matrices de comportamiento puro.

#proposition[distancia a matrices puras][Se definen los conjuntos de matrices *posicionales*, *simbólicas* y *aditivas* como los siguientes subespacios cerrados de $cal(M)_(T-1)(RR)$:
  $
             cal(P) & := {(f(j))_(i j) in cal(M)_(T-1)(RR) "para" f : [T-1] -> RR}, \
             cal(S) & := {(g(i))_(i j) in cal(M)_(T-1)(RR) "para" g : [T-1] -> RR}, \
    cal(P) + cal(S) & = {(f (j) + g (i))_(i j) in cal(M)_(T-1)(RR) "para" f, g : [T-1] -> RR}.
  $
  Además, para $A, B in cal(M)_(T-1)(RR)$ y $cal(C) in {cal(P), cal(S), cal(P) + cal(S)}$, se definen las métricas#footnote[Notar que $d(A, B) = frac(norm(A - B)_F, T - 1)$, con $norm(dot)_F$ la norma de Frobenius. Además, en $d(A, cal(C))$ el mínimo se alcanza, y en una única matriz, pues $cal(C)$ es un subespacio vectorial cerrado.]
  $
    d(A, B)^2 := EE_(i,j) [(A_(i j) - B_(i j))^2], quad d(A, cal(C))^2 := min_(B in cal(C)) d(A, B)^2.
  $

  Luego, para toda matriz contrafactual $A in cal(M)_(T-1)(RR)$, se tienen las siguientes propiedades:
  + *Matrices puras cercanas.*
    $
      & argmin_(B in cal(P)) d(A, B) = (mu + p_j)_(i j) , quad && d(A, cal(P))^2 = Var_i (s_i) + Var_(i,j) (epsilon_(i j)) , \
      & argmin_(B in cal(S)) d(A, B) = (mu + s_i)_(i j) , quad && d(A, cal(S))^2 = Var_j (p_j) + Var_(i,j) (epsilon_(i j)) , \
      & argmin_(B in cal(P) + cal(S)) d(A, B) = (mu + p_j + s_i)_(i j) , quad && d(A, cal(P) + cal(S))^2 = Var_(i,j) (epsilon_(i j)) .
    $
  + *Ratios.* Si $A$ no es constante, entonces:
    $
      P_h = frac(d(A, cal(S))^2, d(A, cal(S))^2 + d(A, cal(P))^2), quad S_h = frac(d(A, cal(P))^2, d(A, cal(S))^2 + d(A, cal(P))^2).
    $
    En particular, $P_h = 1$ si y solo si $A in cal(P)$, $S_h = 1$ si y solo si $A in cal(S)$, y $P_h > S_h$ si y solo si $d(A, cal(P)) < d(A, cal(S))$.
  + *Descomposición ortogonal.* Considerando el producto interno $inner(A, B) := EE_(i,j) [A_(i j) B_(i j)]$ sobre $cal(M)_(T-1)(RR)$, el cual induce la métrica $d$, se definen los siguientes subespacios vectoriales:
    $
      cal(M)_0 & := {A in cal(M)_(T-1)(RR) : EE_(i,j) [A_(i j)] = 0}, \
      cal(E) & := {A in cal(M)_(T-1)(RR) : EE_i [A_(i j)] = 0 "para todo" j "y" EE_j [A_(i j)] = 0 "para todo" i} subset cal(M)_0.
    $
    Con esto, la siguiente suma es directa y ortogonal#footnote[Es decir, $inner(A, B) = 0$ para todo par de matrices $A$ y $B$ de sumandos distintos, y toda $A in cal(M)_0$ se escribe de forma única como la suma de un elemento de cada sumando.]:
    $
      cal(M)_0 = (cal(P) inter cal(M)_0) plus.o (cal(S) inter cal(M)_0) plus.o cal(E) .
    $
    Además, los sumandos tienen dimensiones $T - 2$, $T - 2$ y $(T - 2)^2$, respectivamente. En particular, la dimensión de $cal(M)_0$ es $T(T-2)$.
] <prop:distance-to-pure>

En particular, se observa que el ratio posicional (resp. simbólico) es el cuadrado de la distancia de $A$ al conjunto de las matrices simbólicas (resp. posicionales), dividido por la suma de los cuadrados de sus distancias a las matrices simbólicas y a las posicionales. La @fig:distances representa este resultado.

#figure(
  image("/docs/figures/distances.pdf"),
  caption: [Representación de la @prop:distance-to-pure con la matriz constante $(mu)_(i j)$ en el origen. Las direcciones posicional, simbólica y de interacción son ortogonales, y las matrices aditivas forman el plano gris. Las matrices más cercanas a $A$ son sus proyecciones ortogonales sobre cada subespacio, con los ángulos rectos marcados.],
) <fig:distances>

=== Relación con trabajos anteriores <sec:deviations>

Las definiciones entregadas anteriormente permiten explicar la correlación del ajuste de #cite(<han2025computation>, form: "prose") (@sec:prior-han). Para ver esto, notar que para $d, i in [T-1]$, la matriz $W$ de #cite(<han2025computation>, form: "prose") cumple que $W_(d i) = A_(i, T - d)$ (i.e., restringida al contexto, es la matriz contrafactual, transpuesta e indexada por la distancia $d = T - j$ en lugar de la posición $j$). Luego, reindexando las columnas por $j = T - d$, el ajuste sobre el contexto se realiza minimizando $EE_(i,j) [(A_(i j) - a_(T-j) - b_i)^2]$ sobre las matrices aditivas $cal(P) + cal(S)$, lo cual, de acuerdo a la @prop:distance-to-pure, se consigue en la proyección $a_(T - j) + b_i = mu + p_j + s_i$ (la constante $mu$ se puede repartir de cualquier modo entre $a$ y $b$), y el residuo del ajuste es la interacción $epsilon$. El siguiente resultado permite relacionar la correlación del ajuste con la fracción de interacción.

#corollary[correlación del ajuste aditivo][Si $Var_j (p_j) + Var_i (s_i) > 0$, la correlación de Pearson entre $A_(i j)$ y su proyección aditiva $mu + p_j + s_i$, con $(i, j)$ uniforme en $[T-1]^2$, es
  $
    sqrt(1 - (b_h)_3).
  $] <cor:additive-fit-correlation>

Es decir, la fracción $(b_h)_3$ permite explicar cuánto se alejan los logits de los cabezales entrenados de los cabezales aditivos ideales. En particular, esto explica el buen ajuste aditivo obtenido por #cite(<han2025computation>, form: "prose").

Por otro lado, las nociones de cabezal posicional y simbólico de #cite(<urrutia2026decoupling>, form: "prose") (@sec:prior-urrutia) se pueden leer directamente en la matriz contrafactual. Dado que $d_"pos" (i,j) = A_(i j) - A_(j j)$ y $d_"sym" (i,j) = A_(i j) - A_(i i)$, un cabezal es posicional (en el sentido de la @def:deviations) si y solo si las columnas de $A$ son constantes (i.e., si $A in cal(P)$), y simbólico si y solo si sus filas son constantes (i.e., si $A in cal(S)$). El siguiente resultado relaciona las desviaciones con las distancias de la @prop:distance-to-pure.

#proposition[desviaciones y componentes][
  + *Caso general.* Para todo cabezal y toda entrada,
    $
      D_"pos" = d(A, cal(P))^2 + EE_t [(s_t + epsilon_(t t))^2], quad D_"sym" = d(A, cal(S))^2 + EE_t [(p_t + epsilon_(t t))^2].
    $
  + *Cabezales aditivos.* Si $epsilon = 0$, entonces $D_"pos" = 2 d(A, cal(P))^2$, $D_"sym" = 2 d(A, cal(S))^2$ y, si además $A$ no es constante, el comportamiento normalizado $frac(D_"sym", D_"pos" + D_"sym")$ es igual a $P_h$.
] <prop:deviations-components>

De este modo, el comportamiento normalizado de la @def:deviations y $P_h$ coinciden exactamente en los cabezales aditivos y solo pueden diferir a través de la interacción. Además, este marco les da una lectura geométrica a los comportamientos de #cite(<urrutia2026decoupling>, form: "prose") y los extiende a los cabezales con interacción, donde la interacción aparece como una componente propia.

En los 7 modelos y las 6 tareas de la @fig:simplex, sobre los cabezales de $cal(H)(D)$, el comportamiento normalizado, $frac(D_"sym" (D), D_"pos" (D) + D_"sym" (D))$, es prácticamente idéntico a $P_h (D)$ ($rho_"S"$ de al menos 0.998, y a lo más un 2.5% de los cabezales quedan en lados opuestos de $frac(1, 2)$, todos a distancia menor que 0.061 de dicho valor; ver @fig:urrutia), lo cual se explica, al igual que para la relación con #cite(<han2025computation>, form: "prose"), por la baja interacción de casi todos los cabezales (@sec:ratios).

#figure(
  image("/experiments/01_measure/figures/measure_suite.pdf"),
  caption: [Diferencia entre el comportamiento normalizado y $P_h (D)$, frente a $P_h (D)$, de los cabezales no sink de `Qwen2.5-7B` (un punto por cabezal) en las 6 tareas de la @fig:simplex. El color es la fracción de interacción $b_h (D)_3$. Ambas medidas coinciden sobre la línea discontinua, y los cabezales que quedan en lados opuestos de $frac(1, 2)$ están en las regiones grises.],
) <fig:urrutia>

== Validación del comportamiento <sec:validation>

En esta sección se verificará que los ratios definidos capturan las propiedades y comportamientos deseados para un cabezal dado.

=== Tareas puras <sec:pure-tasks>

El primer criterio de validación consiste en entrenar modelos sobre tareas en las que se sabe qué componente debe usar un cabezal para resolverlas. Para esto, a diferencia de un modelo usual en el que cada vector depende del resto de la entrada a través de las capas anteriores, se considerará un cabezal aislado, que recibe directamente una secuencia de símbolos de un vocabulario finito $cal(V)$. De este modo, la key de una posición depende solo del símbolo que la ocupa, ya que cada símbolo $v in cal(V)$ tiene una key $k(v) in RR^(d_h)$ asociada. El símbolo de la query, $X_T$, se considerará fijo en la posición $T$ (de modo que $q in RR^(d_h)$ también lo está). Así, el logit $L(X_T, T, v, j)$ depende solo del símbolo $v in cal(V)$ y de su posición $j in [T-1]$.

Además, por simplicidad, en esta sección se considerarán solo logits del contexto, $lambda_t = L(X_T, T, X_t, t) = A_(t t)$ para $t in [T-1]$, y cuando haga falta un vector de atención, se utilizará $softmax(lambda_1, ..., lambda_(T-1)) in Delta^(T-1)$ (en particular, no se considerará ningún símbolo $X_0$). Notar que esto no resta generalidad, ya que, por la @eq:attention-factors, los logits $lambda_0$ y $lambda_T$ solo multiplican la atención de todo el contexto por un mismo factor, por lo que no cambian cómo se reparte la atención entre las posiciones del contexto ni qué posición recibe más atención. De este modo, la entrada del cabezal se reduce a su contexto, que se denotará directamente por $X = (X_1, ..., X_(T-1)) in cal(V)^(T-1)$.

#definition[tarea idealizada][Sea $cal(V)$ un vocabulario finito. Una *tarea idealizada* $D$ es una distribución $p_D (X, y)$ sobre pares de un contexto $X = (X_1, ..., X_(T-1)) in cal(V)^(T-1)$ y su respuesta $y in [T-1]$, la cual corresponde a la posición a la que debe atender la query. Se dirá que un cabezal resuelve#footnote[Análogo a que el modelo responda un prompt (@sec:accuracy), con la posición de mayor logit en lugar del token más probable.] $D$ si, en todo par $(X, y)$ con $p_D (X, y) > 0$, asigna el mayor logit a la respuesta y solo a ella, es decir:
  $
    L(X_T, T, X_y, y) > L(X_T, T, X_t, t) quad "para todo" t in [T-1] without {y}.
  $] <def:idealized-task>

Como en la @sec:tasks, los contextos de los ejemplos de esta sección se construyen eligiendo símbolos de $cal(V)$ al azar, de manera uniforme, según una regla fija de la tarea, y la respuesta es la posición que decide esa regla. A partir de la matriz contrafactual $A_(i j) = L(X_T, T, X_i, j)$ de cada contexto $X$ de $D$, es posible preguntarse qué componentes de dicha matriz son necesarias y suficientes para resolver la tarea.

#definition[tarea pura][Una tarea idealizada $D$ es *posicional pura* si
  - Existe un cabezal que resuelve $D$ y que es posicional puro en todo contexto de $D$.
  - Todo cabezal que resuelve $D$ tiene $p != 0$ en todo contexto de $D$.
  Las tareas *simbólicas puras* y *de interacción pura* se definen de forma análoga, con las condiciones $s != 0$ y $epsilon != 0$, respectivamente.] <def:pure-task>

Es decir, en una tarea pura la componente de su vértice basta para resolverla y es necesaria. En particular, ningún cabezal puro de otro vértice la resuelve.

El siguiente resultado da un ejemplo de tarea pura de cada tipo:

#proposition[ejemplos de tareas puras][Sean $T >= 4$ y $cal(V)$ un vocabulario finito.
  + *`shift`.* Dado $u_0 in [T-1]$, sea $D$ la tarea cuyos contextos tienen símbolos $X_t tilde unif(cal(V))$ independientes y cuya respuesta es $y = T - u_0$ (la posición que está $u_0$ lugares antes de la query). Entonces, $D$ es una tarea posicional pura.
  + *`search`.* Dado un conjunto no vacío de símbolos buscados, $cal(B) subset.neq cal(V)$, sea $D$ la tarea cuya respuesta es $y tilde unif([T-1])$ y cuyos contextos tienen, de forma independiente, $X_y tilde unif(cal(B))$ y $X_t tilde unif(cal(V) without cal(B))$ para $t != y$, de modo que el único símbolo buscado está en la respuesta. Entonces, $D$ es una tarea simbólica pura.
  + *`fixed point`.* Para $cal(V) = {v_1, ..., v_(T-1)}$, sea $D$ la tarea cuyo contexto es $X_t = v_(pi(t))$, $t in [T-1]$, con $pi$ uniforme sobre las permutaciones de $[T-1]$ con exactamente un punto fijo, y cuya respuesta es ese punto fijo (la única posición $y$ con $pi(y) = y$). Entonces, $D$ es una tarea de interacción pura. En particular, ningún cabezal aditivo la resuelve.
] <prop:pure-tasks>

Notar que estas tareas son versiones básicas de las tareas definidas en la @sec:task-definitions. Más precisamente, fijando la pregunta y tomando la lista como contexto ($T - 1 = N$), `index`$(N)$ con la posición $n$ es la tarea `shift` con $u_0 = T - n$ (salvo la condición de que la respuesta aparezca una sola vez en la lista), `category`$(N)$ con la categoría $c$ es la tarea `search` con $cal(V) = cal(W)$ y $cal(B) = cal(W)_c$, y `fixed point`$(N)$ es la tarea `fixed point` con $v_m$ la palabra del número $m$.

La @prop:pure-tasks garantiza que la componente del vértice es necesaria y suficiente para resolver una tarea pura, pero no que un cabezal entrenado en ella termine en el vértice, pues podría resolverla con varianza también en otras componentes. Para conocer este comportamiento, se entrena un cabezal de RoPE en cada una de las 3 tareas de la @prop:pure-tasks y se mide su comportamiento. La metodología es la siguiente:
- *Tareas.* Las 3 tareas tienen $T - 1 = 30$ posiciones y $abs(cal(V)) = 30$ símbolos. La tarea `shift` usa $u_0 = 5$ y la tarea `search`, un único símbolo buscado ($abs(cal(B)) = 1$). Así, cada contexto se genera directamente como una sucesión de 30 símbolos, sin texto ni tokenizador.
- *Cabezal.* Se utiliza un único cabezal RoPE (@eq:rope-logit) con $d_h = 32$, sin values ni proyección de salida (la tarea es localizar la respuesta, lo cual decide la atención). De este modo, como $cal(V)$ es finito y la query está fija, sus parámetros son una key $k(v) in RR^(d_h)$ por cada símbolo $v in cal(V)$ y una query $q in RR^(d_h)$. Así, dado un contexto, la predicción del cabezal es la posición de mayor logit $lambda_t$, $t in [T-1]$.
- *Frecuencias RoPE.* Se usan 2 conjuntos de frecuencias para RoPE:
  - La progresión geométrica estándar, $theta_f = 10^(frac(1-f, 4))$ (RoPE con base $beta = 10^4$ y $F=16$). Con esta configuración, solo los 4 planos más rápidos dan más de media vuelta sobre las $T-1=30$ posiciones. No está garantizado que un cabezal puro pueda resolver la tarea.
  - Una progresión aritmética, $theta_f := frac(2 pi (f - 1), T - 1)$, la cual está motivada por la @prop:harmonic-rope. Con esta configuración, existe un cabezal puro que resuelve la tarea, y el experimento permite verificar si el entrenamiento es capaz de encontrarlo.
- *Entrenamiento.* Se minimiza la entropía cruzada entre $softmax(lambda_1, ..., lambda_(T-1))$ y la respuesta $y$ (i.e., se entrena directamente la atención del cabezal para que ponga su masa en la respuesta) usando Adam @kingma2015adam (con tasa de aprendizaje 0.01 y decaimiento coseno hasta 0) durante 3000 pasos, cada uno con un lote de 256 contextos nuevos de $p_D$. La query y las keys se inicializan con entradas normales independientes de media 0 y desviación estándar 0.3. Además, se consideran 5 semillas por tarea y por conjunto de frecuencias (i.e., se entrenan $3 times 2 times 5 = 30$ cabezales en total).

Para la evaluación se generan 2000 contextos de prueba a partir de $p_D$ (los mismos para todos los cabezales de una tarea) y se miden 3 cantidades:
+ *Resolución.* La fracción de contextos de prueba en que el cabezal asigna el mayor logit a la respuesta y solo a ella (@def:idealized-task).
+ *Comportamiento.* El comportamiento $b_h (D)$ del cabezal (estimado usando los contextos de prueba) y su trayectoria durante el entrenamiento, estimada en otros 256 contextos de $p_D$, los mismos en cada paso.
+ *Ediciones.* Si $K in {p, s, epsilon}$ es la componente del vértice de la tarea y $K_t$ su valor en la diagonal (i.e., $p_t$, $s_t$ o $epsilon_(t t)$), se mide la fracción de contextos de prueba que se resuelven con los logits $mu + K_t$ y con los logits $lambda_t - K_t$.

#figure(
  image("/experiments/02_toy_heads/figures/pure_tasks.pdf"),
  caption: [Cabezales de RoPE entrenados en las 3 tareas de la @prop:pure-tasks, con 5 semillas por tarea y por conjunto de frecuencias. (a, b, c) Trayectoria de $b_h in Delta^3$ durante el entrenamiento, desde el punto gris hasta $b_h$ en los contextos de prueba, con la progresión geométrica (azul, punto relleno) y la aritmética (rojo, punto hueco). (d, e) Coordenada del vértice de la tarea en $b_h$ durante el entrenamiento con la progresión geométrica (d) y la aritmética (e): la mediana y el rango sobre las semillas, cada tarea en el color de su vértice. (f) Fracción de los contextos de prueba que resuelve el cabezal intacto y con los logits $mu + K_t$ y $lambda_t - K_t$ (un punto por semilla, relleno con la progresión geométrica y hueco con la aritmética).],
) <fig:pure-tasks>

Los 30 cabezales resuelven su tarea en todos los contextos de prueba y terminan junto a su vértice (@fig:pure-tasks a, b y c), con una coordenada del vértice mayor que 0.9 desde el paso 100 (@fig:pure-tasks d y e). Además, usando los logits $mu + K_t$, los cabezales resuelven todos los contextos, mientras que usando $lambda_t - K_t$ resuelven a lo más un 5% de ellos, excepto en `search` con las frecuencias en progresión aritmética, donde resuelven entre un 19% y un 29% de los contextos (@fig:pure-tasks f). En particular, se concluye que, para los casos estudiados, el descenso de gradiente encuentra la solución pura y que el cabezal resuelve la tarea con la componente que la @prop:pure-tasks declara necesaria, y no es capaz de resolverla sin ella. Por último, notar que, al inicio del entrenamiento, casi todos los cabezales están cerca de la arista simbólico-interacción (@fig:pure-tasks a, b, c), lo cual se explica en la @sec:plane-components.

=== Estabilidad y consistencia <sec:consistency>

Un ratio que describe el comportamiento de un cabezal no debería depender de los prompts con que se mide dentro de una misma tarea, ni variar demasiado entre tareas de distinta naturaleza. Sin embargo, como se verá en el @cor:long-contexts, $P_h$ suele crecer con la longitud del contexto, de modo que una misma tarea con distintos $N$ puede tener ratios distintos sin que cambie lo que hace internamente el cabezal. Por lo tanto, los indicadores de esta sección que agregan varias tareas se calculan entre las tareas de un mismo largo $N$, y la comparación entre distintos valores de $N$ se hace aparte. Para $N in {12, 1024, 4096, 16384}$, se denotará por $cal(D)_N$ el conjunto de todas las tareas de largo $N$ de la @sec:task-definitions, es decir, `index`$(N)$, `category`$(N)$, `last category`$(N)$, `successor`$(N)$, `text`$(N)$ y, si $N = 12$, también `fixed point`$(N)$. Además, $cal(D) := union.big_N cal(D)_N$ será el conjunto de todas las tareas.

Para descomponer la variación de $P_h$ entre cabezales y tareas se usará el siguiente resultado:

#proposition[ley de la varianza total][Sean $Y$ y $Z$ variables aleatorias con valores en los conjuntos finitos $cal(Y)$ y $cal(Z)$, respectivamente, donde cada valor tiene probabilidad positiva, y sea $g : cal(Y) times cal(Z) -> RR$.
  + *Caso general.* Se cumple que
    $
      Var_((Y, Z)) (g(Y, Z)) = Var_Y (EE_((Y, Z)) [g(Y, Z) | Y]) + EE_Y [Var_((Y, Z)) (g(Y, Z) | Y)],
    $
    donde $EE_((Y, Z)) [g(Y, Z) | Y]$ y $Var_((Y, Z)) (g(Y, Z) | Y) := EE_((Y, Z)) [(g(Y, Z) - EE_((Y, Z)) [g(Y, Z) | Y])^2 | Y]$ son la media y la varianza de $g(Y, Z)$ condicionadas a $Y$.
  + *Variables independientes.* Si $Y$ y $Z$ son independientes, entonces $EE_((Y, Z)) [g(Y, Z) | Y] = EE_Z [g(Y, Z)]$ y $Var_((Y, Z)) (g(Y, Z) | Y) = Var_Z (g(Y, Z))$. En particular,
    $
      Var_((Y, Z)) (g(Y, Z)) = Var_Y (EE_Z [g(Y, Z)]) + EE_Y [Var_Z (g(Y, Z))].
    $
] <prop:total-variance>

Para cada modelo se define $cal(H)^* := inter.big_(D in cal(D)) cal(H)(D)$ como el conjunto de los cabezales que no son sink en ninguna de las tareas de $cal(D)$ (i.e., de todos los largos, para comparar los mismos cabezales en todas las mediciones)#footnote[En cada tarea, entre un 49% y un 100% de los cabezales de un modelo no son sink (los modelos Llama tienen más cabezales sink que los Qwen, y la tarea con más cabezales sink es `text`$(12)$ en los 7 modelos), y $cal(H)^*$ conserva entre un 38% (`Llama-3.1-8B`) y un 79% (`Qwen2.5-1.5B`) de ellos.], y para una tarea $D in cal(D)$, se define $P(D) := (P_h (D))_(h in cal(H)^*)$ como la secuencia de los ratios posicionales de estos cabezales en $D$. Luego, sobre $cal(H)^*$ se mide lo siguiente:
+ *Consistencia intra-tareas.* Aquí se busca medir si el orden de los cabezales (según su comportamiento) cambia al estimar $P(D)$ con otros prompts de la misma tarea. Sea $E$ el conjunto de prompts con que se estima $P(D)$ en una tarea $D in cal(D)$ (con $abs(E)$ par) y, para $E_k subset E$, $k in {1,2}$, sea $P(E_k) := (P_h (E_k))_(h in cal(H)^*)$ el vector de los ratios estimados solo con los prompts de $E_k$ (@sec:models). Entonces, se define
  $
    rho_"intra" (D) := EE_((E_1, E_2)) [rho_"S" (P(E_1), P(E_2))],
  $
  donde $(E_1, E_2)$ se distribuye uniformemente sobre las particiones de $E$ con $abs(E_1) = abs(E_2)$. Esta esperanza se estima con 50 particiones elegidas al azar.
+ *Consistencia inter-tareas.* Aquí se busca medir si 2 tareas distintas ordenan a los cabezales del mismo modo. Para 2 tareas distintas $D_1, D_2 in cal(D)$ (del mismo largo o no) se define
  $
    rho_"inter" (D_1, D_2) := rho_"S" (P(D_1), P(D_2)).
  $
  De este modo, la consistencia media entre las tareas de un mismo $cal(D)_N$ es $overline(rho)_"inter" (cal(D)_N) := EE_((D_1, D_2)) [rho_"inter" (D_1, D_2)]$, donde $(D_1, D_2)$ se distribuye uniformemente sobre los pares de tareas distintas de $cal(D)_N$.
+ *Variación entre cabezales.* Aquí se busca medir qué parte de la variación de $P_h$ se debe a diferencias entre cabezales y qué parte a cambios de tarea. Para esto, considerando $h tilde unif(cal(H)^*)$ y $D tilde unif(cal(D)_N)$ independientes, la ley de la varianza total (@prop:total-variance, ítem 1, con $Y = h$, $Z = D$ y $g : cal(H)^* times cal(D)_N -> [0, 1]$ dada por $g(h, D) = P_h (D)$) permite descomponer la variación de $P_h (D)$ según cuánto difieren los cabezales en su ratio posicional medio sobre las tareas y cuánto mueve, en promedio, cada tarea el ratio posicional de un cabezal:
  $
    Var_(h, D) (P_h (D)) & = Var_h (EE_(h, D) [P_h (D) | h]) + EE_h [Var_(h, D) (P_h (D) | h)] \
                         & = Var_h (EE_D [P_h (D)]) + EE_h [Var_D (P_h (D))],
  $
  donde la segunda igualdad se obtiene por independencia de $h$ y $D$ (@prop:total-variance, ítem 2). De este modo, el siguiente cociente indica cuánto de la variación total se explica por la variación entre cabezales:
  $
    eta^2 (cal(D)_N) := frac(Var_h (EE_D [P_h (D)]), Var_(h, D) (P_h (D))) in [0, 1].
  $
  Además, por la descomposición anterior, $1 - eta^2 (cal(D)_N) = frac(EE_h [Var_D (P_h (D))], Var_(h, D) (P_h (D)))$ es la fracción explicada por la variación entre tareas. Notar que $eta^2 (cal(D)_N) = 1$ si cada cabezal tiene el mismo ratio posicional en todas las tareas ($Var_D (P_h (D)) = 0$ para todo cabezal $h$), mientras que $eta^2 (cal(D)_N) = 0$ si todos los cabezales tienen el mismo ratio medio ($EE_D [P_h (D)]$ es igual para todo $h$).
+ *Desviación entre tareas.* Aquí se busca medir, para cada cabezal, la desviación estándar de sus ratios posicionales entre las tareas, usando la mediana sobre los cabezales como valor representativo (así, unos pocos cabezales muy variables no dominan el indicador). Considerando $D tilde unif(cal(D)_N)$:
  $
    sigma_"task" (cal(D)_N) := med_(h in cal(H)^*) sqrt(Var_D (P_h (D))) in [0, frac(1, 2)].
  $
  Notar que se utiliza la desviación estándar y no la varianza para tener las mismas unidades de medida que $P_h$, lo que permite comparar $sigma_"task" (cal(D)_N)$ con los umbrales de clase (0.2 y 0.8), definidos en la @sec:ratios. Además, si se usase la media de las varianzas en lugar de la mediana de las desviaciones estándar, se recuperaría el segundo término de la descomposición anterior, $EE_h [Var_D (P_h (D))]$. Por lo tanto, si bien ambos indicadores miden la variación de un cabezal entre tareas, $eta^2 (cal(D)_N)$ mide la variación en relación con las diferencias entre cabezales, mientras que $sigma_"task" (cal(D)_N)$ mide la variación en las unidades de $P_h$, que son las que deciden si un cabezal cambia de clase o no.
+ *Consistencia de clase.* Aquí se busca medir la fracción de los cabezales cuya clase (posicional, simbólico o mixto) se preserva en todas las tareas de $cal(D)_N$. Denotando por $cl_h (D)$ la clase del cabezal $h$ en la tarea $D in cal(D)$, $c_"class" (cal(D)_N)$ es la fracción de los cabezales que preservan su clase en las distintas tareas:
  $
    c_"class" (cal(D)_N) := frac(abs({h in cal(H)^* : abs({cl_h (D) : D in cal(D)_N}) = 1}), abs(cal(H)^*)).
  $

#figure(
  image("/experiments/01_measure/figures/stability_suite.pdf"),
  caption: [Estabilidad y consistencia del ratio posicional en los 7 modelos, sobre los cabezales de $cal(H)^*$. Arriba, los 5 indicadores, con una fila por modelo y un color por largo $N$: (a) la consistencia intra-tareas de cada tarea (un punto por tarea, en escala logit), (b) la consistencia inter-tareas media, (c) la fracción de la variación de $P_h$ que se debe a diferencias entre cabezales, (d) la desviación mediana de $P_h$ entre tareas y (e) la fracción de los cabezales que conservan su clase. Los valores más altos indican más estabilidad, salvo en (d). Abajo, para cada modelo, (f) la consistencia inter-tareas entre cada par de tareas medidas, agrupadas por $N$ y, en cada grupo, en el orden de la @sec:task-definitions; (g) el rango de $P_h (D)$ de cada cabezal sobre las tareas $D in cal(D)_12$, con los cabezales ordenados por su media (línea negra). El color indica la clase del cabezal si es la misma en todas esas tareas, y las líneas discontinuas son los umbrales de las clases, 0.2 y 0.8.],
) <fig:stability>

Estos 5 indicadores se calculan sobre todas las tareas, las resuelva o no el modelo, pues $P_h (D)$ describe los logits contrafactuales de un cabezal en los prompts de $D$ y no depende de que la respuesta generada sea correcta. Además, como cada tipo tiene a lo más una tarea en cada $cal(D)_N$, separar los indicadores por tipo equivale a separarlos por tarea ($rho_"inter" (D_1, D_2)$ compara cada par de tipos, mientras que $overline(rho)_"inter"$, $eta^2$, $sigma_"task"$ y $c_"class"$ miden la variación entre los tipos de un mismo $cal(D)_N$).

La @fig:stability resume los resultados para estos indicadores. Se observa que, en los 7 modelos revisados, el orden de los cabezales es prácticamente invariante dentro de cada tarea (@fig:stability a; $rho_"intra" (D) >= 0.982$) y se conserva en buena medida de una tarea a otra con el mismo $N$ (@fig:stability b y f; $overline(rho)_"inter" (cal(D)_12)$ oscila entre 0.84 y 0.92 según el modelo). Además, la mayor parte de la variación del ratio posicional está entre cabezales (@fig:stability c; $eta^2 (cal(D)_12)$ oscila entre 0.73 y 0.89) y no entre las tareas (@fig:stability d; $sigma_"task" (cal(D)_12)$ oscila entre 0.059 y 0.114). Aun así, esta oscilación entre tareas es suficiente para cambiar de clase a muchos cabezales (solo entre un 38% y un 56% de los cabezales tiene la misma clase en todas las tareas de $cal(D)_12$, @fig:stability e y g). Esta oscilación viene en buena parte de `text`$(12)$, cuyos prompts tienen 12 tokens, frente a unos 80 en las tareas de lista de $cal(D)_12$, de modo que mezcla un cambio de formato (de una lista a un texto) con uno de longitud: la media de $P_h (D)$ sobre $cal(H)^*$ está entre 0.25 y 0.32 en `text`$(12)$, y entre 0.44 y 0.55 en las demás. Los cambios de clase tampoco desaparecen en los otros largos, donde entre un 52% y un 75% de los cabezales conserva la suya. Por lo tanto, se concluye que el ratio posicional $P_h$ sirve para ordenar cabezales, pero no para clasificarlos con umbrales fijos.

*Listas y texto.* La variación entre tareas de un mismo largo viene sobre todo del formato del prompt y no de la pregunta. Con $N in {1024, 4096, 16384}$, la media de $rho_"inter"$ entre pares de tareas de lista es de al menos 0.96 en los 7 modelos, mientras que entre una tarea de lista y `text`$(N)$ está entre 0.77 y 0.93, y es menor que la anterior en todos los modelos y largos. Lo mismo ocurre con $N = 12$ (al menos 0.93 entre listas, y entre 0.65 y 0.81 entre una lista y `text`$(12)$), donde se suma la diferencia de longitud. Es decir, las preguntas de distinto tipo (@def:task-type) sobre una lista ordenan casi igual a los cabezales, y el orden cambia más al pasar de una lista a un texto natural.

*Umbral de los cabezales sink.* Las conclusiones anteriores se mantienen si los cabezales sink se definen con un umbral de 0.6 o de 0.9 en lugar de 0.8 (@sec:models), aunque la mayor proporción de cabezales sink en una tarea pasa de un 51% a un 88% y a un 30%, respectivamente: con ambos umbrales, $rho_"intra" (D) >= 0.98$ y, en todo largo $N$, $overline(rho)_"inter" (cal(D)_N) >= 0.84$ y $eta^2 (cal(D)_N) >= 0.76$. Con el umbral de 0.6, sin embargo, $cal(H)^*$ conserva menos de un 10% de los cabezales en `Llama-3.2-3B` y en `Llama-3.1-8B`, de modo que en esos 2 modelos el resultado describe a pocos cabezales.

En cuanto a la longitud, el orden de los cabezales cambia más entre $N = 12$ y $N in {4096, 16384}$ que entre $N = 4096$ y $N = 16384$ (@fig:stability f), y el nivel de $P_h$ también cambia: la media de $P_h (D)$ sobre $cal(H)^*$ crece de $N = 1024$ a $N = 4096$ y de $N = 4096$ a $N = 16384$ en las 5 tareas medidas en todos los largos y en los 7 modelos. De $N = 12$ a $N = 1024$, en cambio, no crece en 8 de las 35 combinaciones de tarea y modelo, aunque sí lo hace en todas de $N = 12$ a $N = 4096$. Por lo tanto, combinar tareas con distinto $N$ mezclaría el efecto de la tarea con el de la longitud.

=== Efecto causal de las componentes <sec:causal>

Si bien los ratios posicionales y simbólicos describen los logits contrafactuales de un cabezal, estos no indican necesariamente que el modelo utilice la componente predominante de su comportamiento $b_h in Delta^3$. Por lo tanto, en esta sección se remueven distintas componentes de los logits de atención de un grupo de cabezales para ver si cambia el rendimiento del modelo.

*Grupos de cabezales.* Las ediciones se aplican a grupos de cabezales elegidos según su ratio. Para que esta elección no dependa de los datos con que después se mide el efecto de las ediciones, los ratios se miden en un conjunto de prompts de calibración, $D_"cal"$, el cual se construye a partir de 16 prompts de `text`$(4096)$ tomados del conjunto de validación de PG-19 en lugar del de prueba. Durante la calibración se miden, para cada cabezal de cada modelo, su ratio posicional $P_h (D_"cal")$, su fracción de interacción $b_h (D_"cal")_3$, las varianzas de sus componentes y su atención media sobre el primer token para decidir si es sink o no. Luego, para cada fracción $psi in {0.1, 0.25}$ y $M_psi$ el entero más cercano a $psi abs(cal(H)(D_"cal"))$, se forman 5 grupos de cabezales para cada modelo:
- $G_"pos"^psi$: los $M_psi$ cabezales de $cal(H)(D_"cal")$ de mayor $P_h (D_"cal")$.
- $G_"sym"^psi$: los $M_psi$ cabezales de $cal(H)(D_"cal")$ de mayor $S_h (D_"cal") = 1 - P_h (D_"cal")$.
- $G_"int"^psi$: los $M_psi$ cabezales de $cal(H)(D_"cal") without (G_"pos"^psi union G_"sym"^psi)$ de mayor $b_h (D_"cal")_3$.
- $G_"rand"^psi$: $M_psi$ cabezales de $cal(H)(D_"cal")$ elegidos al azar.
- $G_"all"$: todos los cabezales de $cal(H)(D_"cal")$.
Luego, en cada experimento se aplica la misma edición a todos los cabezales de un mismo grupo.

*Ediciones.* Para un cabezal con entrada $x_0, ..., x_T in RR^(d_"model")$ y cada query en una posición $2 <= r <= T$, sea $A in cal(M)_(r-1)(RR)$ su matriz contrafactual en esa query y $mu in RR$, $p, s in RR^(r-1)$ y $epsilon in cal(M)_(r-1)(RR)$ sus componentes. Si $cal(K) subset {p, s, epsilon}$ son las componentes que se preservan, la edición reemplaza cada logit de atención, $lambda_t = A_(t t)$, $t in [r-1]$, por
$
  tilde(lambda)_t := mu + ind_(p in cal(K)) p_t + ind_(s in cal(K)) s_t + ind_(epsilon in cal(K)) epsilon_(t t),
$
y mantiene los logits de las posiciones $0$ y $r$. En los experimentos se consideran $cal(K) = {s}$, $cal(K) = {p}$ y $cal(K) = {p, s}$. De este modo, $tilde(lambda)$ es la diagonal de la matriz simbólica, posicional o aditiva más cercana a $A$ (ver @prop:distance-to-pure).

*Evaluación.* Cada modelo editado se evalúa en prompts nuevos, independientes de los de $D_"cal"$. Para un prompt $X$, sea $ell(X)$ su log-verosimilitud en el modelo original y $ell_(cal(K), G) (X)$ la del modelo con la edición $cal(K)$ aplicada a los cabezales de $G$. Si $X$ tiene respuesta $y$, entonces $ell(X) := ell(y | X)$ (@sec:accuracy), mientras que si $X$ es un texto $(X_0, ..., X_T)$, entonces $ell(X)$ es la log-verosimilitud media por token,
$
  ell(X) := frac(1, T) sum_(t=1)^T log PP(X_t | X_0, ..., X_(t-1)).
$
Luego, dado un conjunto de prompts $D$, el efecto de la edición $cal(K)$ en el grupo $G$ es la pérdida media de log-verosimilitud,
$
  Delta ell (cal(K), G) := EE_(X tilde unif(D)) [ell(X) - ell_(cal(K), G) (X)],
$
de modo que un valor positivo indica que la edición daña al modelo. El conjunto $D$ depende de si la edición se evalúa en tareas o en texto:
- *Tareas.* Se generan 64 prompts de cada tarea con respuesta para $N = 12$ y 50 de cada una con $N in {1024, 4096}$. Como solo tiene sentido medir cuánto empeora el modelo en una tarea en la que muestra el comportamiento, solo se consideran las tareas evaluadas y sus prompts respondidos (@sec:accuracy). Además, cada tarea se evalúa por separado: $D$ contiene los prompts respondidos de una tarea evaluada de $cal(D)_12$, de $cal(D)_1024$ o de $cal(D)_4096$, de modo que las tareas y los prompts evaluados pueden variar entre modelos, y cada efecto se reporta con el número de prompts y un intervalo de confianza bootstrap al 95% (BCa @efron1987better) sobre ellos. No se agrupan las tareas de un mismo tipo con distinto $N$, pues una edición cambia los logits de todas las posiciones del contexto, de modo que su efecto depende de la longitud del prompt.
- *Texto.* $D$ contiene 16 prompts de `text`$(1024)$.

*Grupo de control.* Si $P_h$ indica qué componente usa cada cabezal, quitar la componente posicional debería dañar más a $G_"pos"^psi$ que a $G_"sym"^psi$, y quitar la componente simbólica debería dañar más a $G_"sym"^psi$ que a $G_"pos"^psi$. Sin embargo, este daño también podría deberse solo a cuánto cambian los logits del cabezal con la edición. Por ejemplo, un cabezal con $P_h$ alto tiene mucha varianza posicional, de modo que quitarle la componente posicional cambia sus logits más que los de un cabezal cualquiera. Para descartar esta explicación, se mide el cambio que produce una edición $cal(K)$ en un cabezal $h$ mediante su *varianza removida*#footnote[Por la @prop:distance-to-pure, la suma de estas varianzas es el cuadrado de la distancia entre la matriz contrafactual del cabezal y la matriz editada.]:
$
  r_cal(K) (h) := EE_(unif(D_"cal")) [Var_(i,j) (epsilon_(i j)) + ind_(p in.not cal(K)) Var_j (p_j) + ind_(s in.not cal(K)) Var_i (s_i)].
$
Luego, para cada modelo, edición $cal(K)$ y grupo $G in {G_"pos"^psi, G_"sym"^psi, G_"int"^psi}$, se forma un grupo de control $C_cal(K) (G)$ del mismo tamaño, con cabezales de $cal(H)(D_"cal")$ fuera de $G$. Para esto, se recorren los cabezales de $G$ de mayor a menor varianza removida y, a cada uno, se le asigna un cabezal de fuera de $G$ (que no haya sido asignado previamente a otro cabezal de $G$) cuya varianza removida sea la más parecida en proporción (i.e., aquel cabezal $h_"control" in cal(H)(D_"cal") \\ G$ que minimice $abs(log r_cal(K) (h_"control") - log r_cal(K) (h))$). De este modo, si la edición daña más a $G$ que a $C_cal(K) (G)$, el daño se debe a qué cabezales se editan y no solo a cuánto cambian sus logits de atención. Notar que para $psi = 0.25$, este emparejamiento es solo aproximado, ya que los cabezales más extremos de un grupo $G$ no tienen cabezales con una varianza removida similar en $cal(H)(D_"cal") \\ G$.

#figure(
  image("/experiments/03_causal/figures/causal_suite.pdf"),
  caption: [$Delta ell (cal(K), G)$ de cada edición en cada tarea evaluada para algún modelo (@sec:accuracy) y en `text`$(1024)$ (columnas), para grupos con $psi = 0.1$ y $psi = 0.25$ (filas), con la media (punto) y el rango (barra) sobre los modelos que resuelven la tarea. Junto al grupo al que apunta cada edición ($G_"pos"^psi$ al quitar $p, epsilon$, $G_"sym"^psi$ al quitar $s, epsilon$ y $G_"int"^psi$ al quitar $epsilon$), la media (punto hueco) y el rango (barra delgada) de su grupo de control $C_cal(K) (G)$; en línea discontinua, la media de $G_"all"$. Ningún modelo resuelve ninguna tarea de $cal(D)_12$, salvo `Llama-3.2-3B` y `Llama-3.1-8B`, que resuelven `last category`$(12)$.],
) <fig:causal>

*Medición reportada.* Los resultados siguientes y la @fig:causal son aún de una medición anterior a esta metodología, en la que cada tarea se evaluó solo en los modelos que la _resuelven_, es decir, con una exactitud de al menos 0.9 sobre 64 prompts con $N = 12$, 32 con $N = 1024$ y 10 con $N = 4096$, en lugar de las tareas evaluadas y sus prompts respondidos.

*Resultados.* Los 7 modelos resuelven `category`$(4096)$, 4 resuelven `successor`$(4096)$ (`Qwen2.5-3B`, `Qwen2.5-7B`, `Llama-3.2-3B` y `Llama-3.1-8B`) y 2 resuelven `last category`$(12)$ (`Llama-3.2-3B` y `Llama-3.1-8B`). En cambio, ningún modelo resuelve `index`$(12)$, `category`$(12)$, `fixed point`$(12)$ ni `successor`$(12)$. Por lo tanto, esta prueba causal solo permite estudiar el efecto de las ediciones en una tarea simbólica, una aditiva, una compuesta y en texto. En cada tarea resuelta y en el texto, quitar la componente posicional daña más a $G_"pos"^psi$ que a $G_"sym"^psi$, y quitar la componente simbólica daña más a $G_"sym"^psi$ que a $G_"pos"^psi$, en las 40 combinaciones#footnote[Considerando cada modelo, cada tamaño de grupo y cada evaluación (las tareas que el modelo resuelve y el texto), se tienen 20 combinaciones por tamaño de grupo, y 40 en total.], y el grupo al azar se daña mucho menos (@fig:causal). En el texto, quitar la componente posicional a $G_"pos"^(0.1)$ aumenta la entropía cruzada entre 1.0 y 4.8 nats por token según el modelo, mientras que a cualquier otro de los grupos $G_"sym"^(0.1)$, $G_"int"^(0.1)$ y $G_"rand"^(0.1)$ la aumenta a lo más 0.32. Por otro lado, el daño no se explica por el tamaño del cambio en los logits: quitar la componente posicional daña más a $G_"pos"^psi$ que a su control en 39 de las 40 combinaciones, y quitar la componente simbólica daña más a $G_"sym"^psi$ que a su control también en 39 de las 40. Por último, quitar la interacción daña mucho menos que quitar la componente posicional o la simbólica, incluso si se hace en todos los cabezales a la vez (a lo más 3.8 nats en las tareas de $cal(D)_4096$, frente a al menos 17.9 nats al quitar la componente simbólica de todos los cabezales), y su daño en $G_"int"^psi$ no supera al de su control de forma consistente (solo en 18 de las 40 combinaciones). Se concluye que, al menos en las tareas resueltas y en el texto, $b_h in Delta^3$ permite identificar la componente que el cabezal utiliza, y que la interacción, pequeña en varianza, pesa en el desempeño mucho menos que la componente posicional o la simbólica.

= Descomposición bajo RoPE <sec:rope>

Las secciones anteriores estudian el comportamiento posicional-simbólico de un cabezal con independencia del mecanismo de atención subyacente.

Dado que los cabezales aditivos tienen una descomposición directa para su matriz contrafactual (ver @prop:additive-encodings), esta sección se enfoca en cabezales tipo RoPE, los cuales utilizan la función de logit de atención $L = L_"RoPE"$ (ver @eq:rope-logit). Además, este mecanismo de atención es el objeto de estudio principal de este trabajo debido a su importancia en los modelos tipo Transformer actuales y a las aplicaciones que se pueden desprender de su análisis (ver @sec:removal).

Dado un cabezal RoPE, su matriz contrafactual $A_(i j) = L_"RoPE" (x_T, T, x_i, j)$ se puede descomponer por planos como $A = frac(1, sqrt(d_h)) sum_(f=1)^F A^f$, donde $A^f in cal(M)_(T-1)(RR)$ es la matriz contrafactual del plano $f in [F]$:
$
  A^f_(i j) := Re[w_i^f zeta_j^f], quad "donde" quad w_i^f := q^f overline(k^f (x_i)) quad "y" quad zeta_j^f := e^(iu (T-j) theta_f).
$ <eq:RoPE-phase-symbolic>

Además, por linealidad de la esperanza, las componentes de $A$ se pueden obtener sumando, con el factor $frac(1, sqrt(d_h))$, las componentes de las matrices contrafactuales $A^f$ de cada plano, $mu^f in RR$, $p^f, s^f in RR^(T-1)$ y $epsilon^f in cal(M)_(T-1)(RR)$.

Por otro lado, si $A^f$ no es constante, se puede definir su comportamiento $b_h^f in Delta^3$ y sus ratios posicional y simbólico, $P_h^f$ y $S_h^f = 1 - P_h^f$, de forma análoga a la @def:behavior, donde por la @prop:distance-to-pure:
$
  P_h^f = frac(d(A^f, cal(S))^2, d(A^f, cal(S))^2 + d(A^f, cal(P))^2), quad d(A^f, cal(S))^2 = Var_j (p_j^f) + Var_(i,j) (epsilon_(i j)^f), quad d(A^f, cal(P))^2 = Var_i (s_i^f) + Var_(i,j) (epsilon_(i j)^f).
$

== Formas cerradas para un plano <sec:plane>

Para empezar el estudio de RoPE, en esta sección se revisarán las propiedades de un único plano $f in [F]$. Se comenzará describiendo los estadísticos principales que gobiernan un plano, y luego se realizará la descomposición posicional-simbólica a nivel de plano.

=== Estadísticos <sec:statistics>

La @eq:RoPE-phase-symbolic descompone la matriz contrafactual en un *factor simbólico*, $w_i^f in CC$, el cual depende solo del contenido de $x_i$, y en una *fase*, $zeta_j^f in S^1 := {z in CC : abs(z) = 1}$, la cual depende solo de la posición. La @tab:statistics define 4 estadísticos fundamentales asociados a ambas cantidades.

#figure(
  ruled-table(
    ([*estadístico*], [*factores simbólicos* $w_i^f$], [*fases* $zeta_j^f$]),
    columns: 3,
    align: (left, center, center),
    inset: (x: 8pt, y: 5pt),
    [centro de masa], [$tilde(w)^f := EE_i [w_i^f]$], [$tilde(zeta)^f := EE_j [zeta_j^f]$],
    [desviación], [$circle(w)_i^f := w_i^f - tilde(w)^f$], [$circle(zeta)_j^f := zeta_j^f - tilde(zeta)^f$],
    [varianza],
    [$sigma_(w,f)^2 := EE_i [abs(circle(w)_i^f)^2]$],
    [$sigma_(zeta,f)^2 := EE_j [abs(circle(zeta)_j^f)^2]$],
    [pseudovarianza],
    [$gamma_w^f := EE_i [(circle(w)_i^f)^2]$],
    [$gamma_zeta^f := EE_j [(circle(zeta)_j^f)^2]$],
  ),
  caption: [Los estadísticos de un plano.],
) <tab:statistics>

En ambos casos, el centro de masa define lo común entre todos los símbolos o posiciones, mientras que la desviación (diferencia con el centro de masa) define lo que es propio de cada símbolo o posición de manera individual. Por otro lado, la varianza de una variable aleatoria compleja $z$, $Var(z) := EE_z [abs(z - EE_z [z])^2] in RR$, se interpreta igual que en el caso real (distancia cuadrática media al centro de masa), mientras que su pseudovarianza#footnote[Notar que, por la desigualdad triangular, $abs(gamma) <= EE_z [abs(z - EE_z [z])^2] = Var(z)$.], $gamma := EE_z [(z- EE_z [z])^2] in CC$, se puede interpretar mediante PCA en $RR^2$:

#proposition[pseudovarianza y PCA][Sea $z$ una variable aleatoria compleja de media 0, con varianza $sigma^2 in RR$ y pseudovarianza $gamma in CC$. Entonces, vista como un vector aleatorio de $RR^2$, $z$ tiene sus componentes principales en los ángulos $frac(arg(gamma), 2)$ y $frac(arg(gamma), 2) + frac(pi, 2)$, con varianzas $frac(sigma^2 + abs(gamma), 2)$ y $frac(sigma^2 - abs(gamma), 2)$ respectivamente.

  En particular, si $gamma = 0$, toda dirección es principal (con varianza $frac(sigma^2, 2)$) y, si $sigma^2 > 0$, el cociente $frac(abs(gamma), sigma^2) in [0, 1]$ indica qué tan alargada es la elipse de componentes principales (vale 0 en un círculo y 1 en un segmento).] <prop:pseudovariance-pca>

De este modo, la varianza mide la dispersión general de la nube de puntos de muestras de $z$, mientras que la pseudovarianza mide su forma y su orientación. La @fig:pseudovariance muestra un ejemplo de la @prop:pseudovariance-pca y la @fig:statistics muestra los estadísticos de la @tab:statistics para factores simbólicos y fases sintéticos.

#figure(
  image("/docs/figures/pseudo_variance_pca.pdf"),
  caption: [Visualización de la @prop:pseudovariance-pca para muestras de una variable aleatoria compleja $z$. Se muestra la elipse de PCA (a 1 y 2 desviaciones estándar) y sus direcciones principales.],
) <fig:pseudovariance>

Por otro lado, considerando que $Var(z) = EE_z [abs(z)^2] - abs(EE_z [z])^2$ y dado que $zeta_j^f in S^1$:
$
  abs(tilde(w)^f)^2 + sigma_(w,f)^2 = EE_i [abs(w_i^f)^2], quad
  abs(tilde(zeta)^f)^2 + sigma_(zeta,f)^2 = 1.
$ <eq:budget>
En particular, para las fases, se puede describir el reparto entre lo común y lo propio de cada posición usando un único número (e.g., $sigma_(zeta,f)^2 in [0, 1]$). En cambio, dado que los factores simbólicos no tienen un módulo fijo ($abs(tilde(w)^f)^2$ y $sigma_(w,f)^2$ dependen de la entrada), su suma $EE_i [abs(w_i^f)^2] = abs(q^f)^2 EE_i [abs(k^f (x_i))^2]$ no es constante, y se define como el *presupuesto* del plano#footnote[El presupuesto es la energía media de los factores simbólicos, donde la energía de una señal compleja es su módulo al cuadrado. Como $abs(zeta_j^f) = 1$, la rotación no cambia esta energía.], el cual no depende de la rotación. Como $abs(zeta_j^f) = 1$, el logit $A^f_(i j) = Re[w_i^f zeta_j^f]$ cumple $(A^f_(i j))^2 <= abs(w_i^f)^2$, de modo que, por la @prop:variance-decomposition, el presupuesto acota la suma de las varianzas de las componentes del plano:
$
  (mu^f)^2 + Var_j (p_j^f) + Var_i (s_i^f) + Var_(i,j) (epsilon_(i j)^f) = EE_(i,j) [(A^f_(i j))^2] <= EE_i [abs(w_i^f)^2].
$ <eq:budget-bound>
Por este motivo, las varianzas de un plano se medirán respecto de su presupuesto, lo que permite llevarlas al intervalo $[0, 1]$ y comparar planos y cabezales con keys de distinta norma.

#figure(
  image("/docs/figures/statistics.pdf"),
  caption: [Los estadísticos de la @tab:statistics en ejemplos sintéticos. La flecha denota el centro de masa, los segmentos grises las desviaciones, los círculos (de radio $sigma_(w,f)$ o $sigma_(zeta,f)$) en torno al centro de masa representan la distancia típica de un punto al centro (varianza), y la elipse representa la pseudovarianza según la @prop:pseudovariance-pca. Arriba, factores simbólicos de igual varianza. Abajo, fases de 32 posiciones.],
) <fig:statistics>

Considerando que RoPE inyecta la información posicional rotando planos, se dirá que el plano $f in [F]$ es *lento* si $sigma_(zeta,f)^2 < 0.1$, *rápido* si $sigma_(zeta,f)^2 > 0.9$ y *de transición* en otro caso#footnote[Al igual que para los umbrales posicionales y simbólicos, estos valores son arbitrarios, y se usarán únicamente para clasificar los planos de manera cualitativa.] (notar que, gracias a la @eq:budget, se podría haber utilizado $abs(tilde(zeta)^f)^2$ para definir los umbrales).

Dado que las fases solo dependen de la posición $j in [T-1]$ y no de la entrada $x_1,...,x_T in RR^(d_"model")$, los estadísticos de fase se pueden precomputar para cualquier prompt. Más aún, se pueden obtener de forma cerrada en términos de una sola función.

#definition[kernel de Dirichlet normalizado][Para $N in NN$, el *kernel de Dirichlet normalizado*#footnote[El kernel de Dirichlet usual, $sum_(n=-N)^N e^(iu n theta) = frac(sin((N + frac(1, 2)) theta), sin(frac(theta, 2)))$, es una suma de $2N + 1$ exponenciales y vale $2N + 1$ en 0. En cambio, $delta_N$ es, salvo una fase, la media de $N$ exponenciales consecutivas, $frac(1, N) sum_(n=1)^N e^(iu n theta) = e^(iu (N+1) frac(theta, 2)) delta_N (theta)$, y vale 1 en 0.] es la función $delta_N : (-2 pi, 2 pi) -> RR$ dada por
  $
    delta_N (theta) := frac(sin(frac(N theta, 2)), N sin(frac(theta, 2))) quad "si" theta != 0,
  $
  donde se considera $delta_N (0) := 1$ por continuidad.] <def:dirichlet-kernel>

La @fig:dirichlet muestra este kernel para distintos valores de $N$, y la @prop:dirichlet enuncia algunas de sus propiedades. En particular, a medida que $N$ crece, aumenta la cantidad de oscilaciones y, en términos del número de vueltas#footnote[Con $N = T - 1$, $v_(T-1) (theta_f)$ es el número de vueltas que da la rotación del plano $f$ sobre el contexto.], $v_N (theta) := frac(N theta, 2 pi)$, el kernel es $frac(sin(pi v_N (theta)), pi v_N (theta))$ multiplicado por un factor que depende solo de $theta$ y que es casi 1 si $theta$ es pequeño (a lo más 1.05 si $abs(theta) <= 1$; ver @prop:dirichlet, ítem 4). De este modo, si $theta$ es pequeño, el kernel depende de $N$ y de $theta$ casi solo a través de $v_N (theta)$.

#figure(
  image("/docs/figures/dirichlet_kernel.pdf"),
  caption: [Kernel de Dirichlet normalizado. (a) $delta_N$ para $N in {4, 8, 32}$. Se observa que es par y su módulo está acotado por 1, con igualdad solo en 0. (b) $delta_8$, con sus ceros en $frac(2 pi m, 8)$, $0 < abs(m) < 8$, y en gris la cota $abs(delta_8 (theta)) <= frac(1, 8 abs(sin(frac(theta, 2))))$ que entrega la @prop:dirichlet, ítem 2. (c) $delta_4$ y $delta_8$ junto a su aproximación $frac(sin(pi v_N (theta)), pi v_N (theta))$, la cual se aleja del kernel a medida que $abs(theta)$ crece.],
) <fig:dirichlet>

#proposition[propiedades del kernel de Dirichlet][Sea $N >= 2$ un entero.
  + *Paridad.* $delta_N (-theta) = delta_N (theta)$ para todo $theta in (-2 pi, 2 pi)$.
  + *Cotas.* $abs(delta_N (theta)) <= 1$, con igualdad solo en $theta = 0$, y $abs(delta_N (theta)) <= frac(1, N abs(sin(frac(theta, 2))))$ si $theta != 0$.
  + *Ceros.* $delta_N (theta) = 0$ si y solo si $theta = frac(2 pi m, N)$ para algún $m in ZZ$ con $0 < abs(m) < N$.
  + *Vueltas.* Para $0 < abs(theta) < 2 pi$, en términos del número de vueltas $v_N (theta) = frac(N theta, 2 pi)$,
    $
      delta_N (theta) = frac(theta \/ 2, sin(theta \/ 2)) dot frac(sin(pi v_N (theta)), pi v_N (theta)),
    $
    donde el factor $frac(theta \/ 2, sin(theta \/ 2))$ depende solo de $theta$, crece con $abs(theta)$, tiende a 1 cuando $theta -> 0$ y es a lo más 1.05 si $abs(theta) <= 1$. En particular, $delta_N (frac(2 pi v, N)) -> frac(sin(pi v), pi v)$ cuando $N -> infinity$, para todo $v != 0$.
] <prop:dirichlet>

El siguiente resultado expresa los estadísticos de fase de la @tab:statistics usando el kernel de Dirichlet normalizado:

#proposition[momentos de fase][Para $theta in (-2 pi, 2 pi)$, $EE_j [e^(iu (T-j) theta)] = e^(iu T frac(theta, 2)) delta_(T-1) (theta)$. En particular, para todo plano $f in [F]$:
  + *Centro de masa.* $tilde(zeta)^f = e^(iu T frac(theta_f, 2)) delta_(T-1) (theta_f)$.
  + *Desviación.* $circle(zeta)_j^f = e^(iu T frac(theta_f, 2)) (e^(iu (frac(T, 2) - j) theta_f) - delta_(T-1) (theta_f))$.
  + *Varianza.* $sigma_(zeta,f)^2 = 1 - delta_(T-1) (theta_f)^2$.
  + *Pseudovarianza.* $gamma_zeta^f = e^(iu T theta_f) (delta_(T-1) (2 theta_f) - delta_(T-1) (theta_f)^2)$.
] <prop:phase-moments>

En lo que sigue se trabajará con los símbolos de la @tab:statistics, pues las expresiones resultantes se leen como productos de lo común y lo propio de los factores simbólicos y de las fases. Sin embargo, en cualquiera de los resultados siguientes, los estadísticos de fase se pueden sustituir por las formas cerradas de la @prop:phase-moments.

Notar que estas formas cerradas permiten explicar el régimen lento-rápido de los planos (@fig:phase-moments). Por la @prop:dirichlet, ítem 4, y dado que $theta_f <= 1$ en los modelos considerados#footnote[En la progresión geométrica de la @sec:attention, $theta_f = beta^(-frac(f - 1, F)) <= beta^0 = 1$ para toda base $beta > 1$, con igualdad en el plano $f = 1$, de modo que el máximo es 1 cualquiera sea la base.], $delta_(T-1) (theta_f)$ se puede aproximar por $frac(sin(pi v_(T-1) (theta_f)), pi v_(T-1) (theta_f))$ (salvo un factor de a lo más 1.05), de modo que los estadísticos de fase dependen de $theta_f$ y de $T$ casi solo a través del número de vueltas que da el plano sobre el contexto. Así, $abs(tilde(zeta)^f) = abs(delta_(T-1) (theta_f))$ vale 1 en un plano que no rota (recordar que, por continuidad, $delta_(T-1) (0) = 1$), cae a 0 en la primera vuelta y después no vuelve a superar un tercio (si da al menos una vuelta, $theta_f in [frac(2 pi, T - 1), pi)$, y, por la @prop:dirichlet, ítem 2, $abs(delta_(T-1) (theta_f)) <= frac(1, (T - 1) sin(frac(pi, T - 1))) <= frac(1, 3)$ si $T - 1 >= 6$, pues $N sin(frac(pi, N))$ crece con $N$ y vale 3 en $N = 6$). De forma similar, como $sigma_(zeta,f)^2 = 1 - delta_(T-1) (theta_f)^2$, un plano es lento si $abs(delta_(T-1) (theta_f)) > sqrt(0.9)$ y rápido si $abs(delta_(T-1) (theta_f)) < sqrt(0.1)$. Con la aproximación anterior, $frac(sin(pi v), pi v)$ baja de $sqrt(0.9)$ en $v approx 0.18$ y de $sqrt(0.1)$ en $v approx 0.74$ (y después no vuelve a superar 0.22). Es decir, un plano es lento si da menos de 0.18 vueltas sobre el contexto, y rápido si da más de 0.74. Estos umbrales en vueltas son los de la aproximación para frecuencias pequeñas, mientras que la clasificación usa el valor exacto $sigma_(zeta,f)^2 = 1 - delta_(T-1) (theta_f)^2$, cuyos umbrales en vueltas dependen también de $theta_f$, a través del factor $frac(theta_f \/ 2, sin(theta_f \/ 2))$ de la @prop:dirichlet, ítem 4. Por otro lado, $abs(gamma_zeta^f)$ es pequeña en ambos regímenes. En efecto, en un plano lento las fases ocupan un arco corto del círculo, por lo que su varianza es casi nula, así que $abs(gamma_zeta^f) <= sigma_(zeta,f)^2$ también lo es. En un plano rápido, las fases dan varias vueltas y se reparten casi uniformemente por el círculo, por lo que $abs(gamma_zeta^f) approx 0$. Solo en un plano de transición $abs(gamma_zeta^f)$ puede tomar valores no despreciables, ya que, con la aproximación anterior y $v_(T-1) (2 theta_f) = 2 v$, la @prop:phase-moments da $abs(gamma_zeta^f) approx abs(frac(sin(2 pi v), 2 pi v) - (frac(sin(pi v), pi v))^2)$, cuyo máximo es cercano a 0.42. Por último, un mismo plano da más vueltas en un contexto más largo, de modo que, al aumentar el largo del contexto, la transición se desplaza hacia frecuencias menores y algunos planos lentos pasan a ser rápidos (@sec:context-length).

#figure(
  image("/experiments/01_measure/figures/phase_moments_real.pdf"),
  caption: [Los estadísticos de fase de la @prop:phase-moments en función de la frecuencia $theta_f$, para 2 longitudes de contexto (filas).],
) <fig:phase-moments>

=== Componentes y comportamiento de un plano <sec:plane-components>

#block(
  breakable: false,
)[#proposition[formas cerradas por plano][Para todo plano $f in [F]$, las componentes de su matriz contrafactual, $A^f in cal(M)_(T-1)(RR)$, son:
  $
    mu^f = Re[tilde(w)^f tilde(zeta)^f], quad p_j^f = Re[tilde(w)^f circle(zeta)_j^f], quad s_i^f = Re[circle(w)_i^f tilde(zeta)^f], quad epsilon_(i j)^f = Re[circle(w)_i^f circle(zeta)_j^f],
  $
  donde las varianzas de las componentes tienen forma cerrada:
  $
                  Var_j (p_j^f) & = frac(1, 2) (abs(tilde(w)^f)^2 sigma_(zeta,f)^2 + Re[(tilde(w)^f)^2 gamma_zeta^f]), \
                  Var_i (s_i^f) & = frac(1, 2) (sigma_(w,f)^2 abs(tilde(zeta)^f)^2 + Re[gamma_w^f (tilde(zeta)^f)^2]), \
    Var_(i,j) (epsilon_(i j)^f) & = frac(1, 2) (sigma_(w,f)^2 sigma_(zeta,f)^2 + Re[gamma_w^f gamma_zeta^f]).
  $
  En particular, sus distancias a las matrices posicionales, simbólicas y aditivas son:
  $
             d(A^f, cal(P))^2 & = frac(1, 2) (sigma_(w,f)^2 + Re[gamma_w^f EE_j [(zeta_j^f)^2]]), \
             d(A^f, cal(S))^2 & = frac(1, 2) (EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2 + Re[EE_i [(w_i^f)^2] gamma_zeta^f]), \
    d(A^f, cal(P) + cal(S))^2 & = frac(1, 2) (sigma_(w,f)^2 sigma_(zeta,f)^2 + Re[gamma_w^f gamma_zeta^f]).
  $
] <prop:plane-closed-forms>]

La @fig:plane-components visualiza esta descomposición. Se observa que cada componente es la parte real del producto de lo común o lo propio de los factores simbólicos por lo común o lo propio de las fases. En particular, si $circle(zeta)_j^f = 0$ para todo $j in [T-1]$ (i.e., $theta_f = 0$, por lo que el plano no rota), entonces $p^f = 0$ y $epsilon^f = 0$. De forma análoga, si $circle(w)_i^f = 0$ para todo $i in [T-1]$ (factores simbólicos iguales), entonces $s^f = 0$ y $epsilon^f = 0$. Por último, si $tilde(w)^f = tilde(zeta)^f = 0$, entonces $mu^f = 0$ y $p^f = s^f = 0$. Además, la distancia a las matrices posicionales depende de las fases solo a través de $EE_j [(zeta_j^f)^2]$, y la distancia a las matrices simbólicas depende de los factores simbólicos solo a través de $EE_i [abs(w_i^f)^2]$ y $EE_i [(w_i^f)^2]$, sin separar lo común de lo propio.

#figure(
  image("/docs/figures/plane_parts.pdf"),
  caption: [La @prop:plane-closed-forms en un ejemplo sintético para $T - 1 = 12$. La fila superior muestra lo común ($tilde(zeta)^f$) y lo propio ($circle(zeta)_j^f$) de las fases, mientras que la columna izquierda muestra lo común ($tilde(w)^f$) y lo propio ($circle(w)_i^f$) de los factores simbólicos. Cada celda es la parte real del producto de su fila por su columna, y la suma de las 4 celdas permite recuperar $A^f$.],
) <fig:plane-components>

*Media y desviación de las keys.* #cite(<han2025computation>, form: "prose") (@sec:prior-han) separan cada key de un plano lento en su media sobre los símbolos y su desviación. Como $w_i^f = q^f overline(k^f (x_i))$, la media de las keys da el centro de masa, $tilde(w)^f = q^f overline(tilde(k)^f)$, y la desviación de cada key da $circle(w)_i^f$, así que la @prop:plane-closed-forms entrega una separación análoga en todo plano, con la fase media $tilde(zeta)^f$ en lugar de 1, lo que hace ortogonales los 3 términos:
$
  A^f_(i j) = underbrace(Re[tilde(w)^f zeta_j^f], "solo la posición") + underbrace(Re[circle(w)_i^f tilde(zeta)^f], "solo el símbolo") + underbrace(Re[circle(w)_i^f circle(zeta)_j^f], "resto"),
$
donde el primer término es $mu^f + p_j^f$, el segundo es $s_i^f$ y el resto es la interacción $epsilon_(i j)^f$. El resto es pequeño en los planos lentos, como observan #cite(<han2025computation>, form: "prose"), y el @cor:plane-bounds dice cuánto lo es en cualquier plano.

*Decaimiento con la distancia.* Por la @prop:plane-closed-forms, el logit promedio sobre los símbolos en la posición $j$ es $mu + p_j$, con $p_j = frac(1, sqrt(d_h)) sum_f Re[tilde(w)^f circle(zeta)_j^f]$. Así, solo puede decaer con la distancia a través de los centros de masa, y con keys de media 0 ($tilde(w)^f = 0$ en todo plano) no decae, lo que es la forma, en una entrada, del resultado gaussiano de #cite(<barbero2025round>, form: "prose") (@sec:prior-barbero).

El siguiente corolario acota las varianzas de la @prop:plane-closed-forms y mide qué fracción de la cota se utiliza efectivamente:

#block(breakable: false)[#corollary[cotas para las varianzas][Para todo plano $f in [F]$:
  + *Cotas.*
    $
      Var_j (p_j^f) <= abs(tilde(w)^f)^2 sigma_(zeta,f)^2, quad Var_i (s_i^f) <= sigma_(w,f)^2 abs(tilde(zeta)^f)^2, quad Var_(i,j) (epsilon_(i j)^f) <= sigma_(w,f)^2 sigma_(zeta,f)^2.
    $
  + *Holgura de las cotas.* Si las cotas anteriores son positivas, entonces:
    $
      abs(frac(Var_j (p_j^f), abs(tilde(w)^f)^2 sigma_(zeta,f)^2) - frac(1, 2)) <= frac(abs(gamma_zeta^f), 2 sigma_(zeta,f)^2), quad abs(frac(Var_i (s_i^f), sigma_(w,f)^2 abs(tilde(zeta)^f)^2) - frac(1, 2)) <= frac(abs(gamma_w^f), 2 sigma_(w,f)^2), quad abs(frac(Var_(i,j) (epsilon_(i j)^f), sigma_(w,f)^2 sigma_(zeta,f)^2) - frac(1, 2)) <= frac(abs(gamma_zeta^f), 2 sigma_(zeta,f)^2).
    $
] <cor:plane-bounds>]

Notar que cada cota es el producto de un estadístico simbólico y uno de fase, de modo que basta que uno de los 2 factores sea pequeño para que la varianza que acota también lo sea:
- Una varianza posicional alta exige que las keys compartan una dirección ($abs(tilde(w)^f)^2$ grande) y que las fases se dispersen alrededor del círculo unitario ($sigma_(zeta,f)^2$ grande).
- Una varianza simbólica alta exige que las keys se dispersen ($sigma_(w,f)^2$ grande) y que las fases no se repartan de manera uniforme alrededor del círculo unitario ($abs(tilde(zeta)^f)^2 = 1 - sigma_(zeta,f)^2$ grande).
- Una varianza de interacción alta exige que se dispersen tanto las keys como las fases ($sigma_(w,f)^2$ y $sigma_(zeta,f)^2$ grandes).

#figure(
  image("/experiments/01_measure/figures/plane_bounds_real.pdf"),
  caption: [El @cor:plane-bounds en `Qwen2.5-7B` (a, b, c) y en los 7 modelos (d, e), sobre `text`$(1024)$, con las varianzas promediadas sobre los prompts. (a, b, c) Las cotas en un plano lento, uno de transición y uno rápido, promediadas sobre los cabezales no sink. Aquí, cada panel es un cuadrado de área 1, dividido a lo ancho en $frac(abs(tilde(w)^f)^2, EE_i [abs(w_i^f)^2])$ y $frac(sigma_(w,f)^2, EE_i [abs(w_i^f)^2])$ y a lo alto en $abs(tilde(zeta)^f)^2$ y $sigma_(zeta,f)^2$, de modo que el área de cada celda es la cota de una componente relativa al presupuesto, y su parte sólida es la varianza medida. (d) Cada varianza relativa al presupuesto (@eq:budget-bound), y (e) relativa a su cota, sobre los pares $(h, f) in cal(H)(D) times [F]$, en función de la frecuencia. En (e), la banda del ítem 2 se muestra solo para las varianzas posicional y de interacción, pues la de la varianza simbólica depende de $gamma_w^f$.],
) <fig:plane-bounds>

La @fig:plane-bounds a, b, c muestra este trade-off entre los 2 factores que definen cada cota.

Por otro lado, la holgura de las cotas (@cor:plane-bounds, ítem 2) indica que cada varianza es la mitad de su cota, salvo un margen fijado por la pseudovarianza relativa a la varianza (que, por la @prop:pseudovariance-pca, determina qué tan alargada es la nube de fases o de factores simbólicos). La @fig:plane-bounds e muestra esta propiedad. Se observa que el cociente entre las varianzas medidas y sus cotas en las componentes simbólicas y de interacción es $frac(1, 2)$ en todos los planos, mientras que para las componentes posicionales esto se cumple en los planos rápidos, pero no en los planos lentos y de transición. Sin embargo, en esos planos la componente posicional es despreciable, tal como se observa en la @fig:plane-bounds d. Se concluye que, en la práctica, cada varianza es la mitad de su cota o es despreciable.

Como los ratios de un plano son cocientes de distancias, el siguiente resultado acota primero las distancias de la @prop:plane-closed-forms y luego, combinando una cota superior en el numerador con una inferior en el denominador (y viceversa), el ratio posicional:

#block(breakable: false)[#proposition[cotas para las distancias y el ratio posicional][Para todo plano $f in [F]$:
  + *Distancias.* Bandas permitidas para las distancias (izquierda) y cotas superiores que se deducen de cada banda (derecha):
      $ abs(d(A^f, cal(P))^2 - frac(1, 2) sigma_(w,f)^2) & <= frac(1, 2) abs(gamma_w^f), & quad d(A^f, cal(P))^2 & <= sigma_(w,f)^2, \
      abs(d(A^f, cal(S))^2 - frac(1, 2) EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2) & <= frac(1, 2) EE_i [abs(w_i^f)^2] abs(gamma_zeta^f), & quad d(A^f, cal(S))^2 & <= EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2, \
      abs(d(A^f, cal(P) + cal(S))^2 - frac(1, 2) sigma_(w,f)^2 sigma_(zeta,f)^2) & <= frac(1, 2) abs(gamma_w^f) abs(gamma_zeta^f), & quad d(A^f, cal(P) + cal(S))^2 & <= sigma_(w,f)^2 sigma_(zeta,f)^2. $
  + *Ratio posicional.* Si $A^f$ no es constante y $sigma_(w,f)^2, sigma_(zeta,f)^2 > 0$, entonces:
    $
      frac(EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 - abs(gamma_zeta^f)), EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 - abs(gamma_zeta^f)) + sigma_(w,f)^2 + abs(gamma_w^f)) <= P_h^f <= frac(EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 + abs(gamma_zeta^f)), EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 + abs(gamma_zeta^f)) + sigma_(w,f)^2 - abs(gamma_w^f)).
    $
] <prop:behavior-bounds>]

De este modo, si las pseudovarianzas son pequeñas, $P_h^f approx frac(sigma_(zeta,f)^2, sigma_(zeta,f)^2 + sigma_(w,f)^2 \/ EE_i [abs(w_i^f)^2])$ (i.e., el ratio posicional compara la parte propia de las fases con la parte propia del presupuesto de los factores simbólicos). De hecho, en la práctica, basta que la pseudovarianza de las fases sea pequeña, lo que ocurre en los planos lentos y rápidos (ver @sec:statistics). Por lo tanto, se tienen las siguientes caracterizaciones para cada tipo de plano:
- *Planos rápidos* ($sigma_(zeta,f)^2 approx 1$). Como $EE_j [(zeta_j^f)^2] approx 0$ (@prop:phase-moments), la pseudovarianza simbólica no afecta las distancias (@prop:plane-closed-forms) y la componente simbólica es despreciable. Luego:
    $
      P_h^f approx frac(abs(tilde(w)^f)^2 + sigma_(w,f)^2, abs(tilde(w)^f)^2 + 2 sigma_(w,f)^2) in [frac(1, 2), 1], quad b_h^f approx frac((abs(tilde(w)^f)^2, 0, sigma_(w,f)^2), abs(tilde(w)^f)^2 + sigma_(w,f)^2).
    $
    Por lo tanto, el plano es posicional si las keys comparten una dirección ($abs(tilde(w)^f)^2$ grande frente a $sigma_(w,f)^2$), y de interacción si se dispersan en torno a 0 ($tilde(w)^f approx 0$, con $P_h^f approx frac(1, 2)$).
- *Planos lentos* ($sigma_(zeta,f)^2 approx 0$). Por el @cor:plane-bounds, las componentes posicional y de interacción son despreciables, independientemente del valor de la pseudovarianza simbólica. Además, si las keys no están sobre una recta ($sigma_(w,f)^2 > abs(gamma_w^f)$), la cota superior de la @prop:behavior-bounds, ítem 2, y $abs(gamma_zeta^f) <= sigma_(zeta,f)^2$ permiten obtener
    $
      P_h^f <= frac(2 EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2, sigma_(w,f)^2 - abs(gamma_w^f)) approx 0,
    $
    de modo que $b_h^f approx (0, 1, 0)$ y el plano es simbólico.
- *Planos de transición.* En este tipo de planos, ambas pseudovarianzas pesan, y el comportamiento pasa gradualmente de simbólico a posicional o de interacción a medida que la frecuencia crece.
Por otro lado, en cualquier régimen, un plano con keys sin dirección común ($tilde(w)^f = 0$) no tiene componente posicional y uno con keys iguales ($sigma_(w,f)^2 = 0$) no tiene componente simbólica ni de interacción (lo primero permite explicar por qué los cabezales de la @sec:pure-tasks, con keys iniciales al azar, comienzan su entrenamiento cerca de la arista simbólico-interacción de la @fig:pure-tasks). Luego, como $tilde(w)^f$ y $sigma_(w,f)^2$ dependen de las keys de la entrada y $sigma_(zeta,f)^2$ de la longitud del contexto, el comportamiento de un plano depende tanto de la entrada como del largo del prompt.

#figure(
  image("/experiments/01_measure/figures/plane_behavior.pdf"),
  caption: [La @prop:behavior-bounds en los 7 modelos, sobre `text`$(1024)$ y los pares $(h, f) in cal(H)(D) times [F]$, en función de la frecuencia. (a) Las 3 distancias relativas al presupuesto y los extremos de sus intervalos del ítem 1 (discontinuas). (b) $P_h^f$, el extremo inferior del ítem 2 y la aproximación $frac(sigma_(zeta,f)^2, sigma_(zeta,f)^2 + sigma_(w,f)^2 \/ EE_i [abs(w_i^f)^2])$. (c) Las medianas de las coordenadas de $b_h^f$ por frecuencia, renormalizadas para que sumen 1, como áreas apiladas, y los mismos bordes para cada modelo (gris), con los límites de los planos lentos y rápidos en línea punteada. Como $gamma_w^f$ no se mide, en los intervalos se usa su máximo, $abs(gamma_w^f) = sigma_(w,f)^2$, de modo que el extremo superior de $P_h^f$ es 1 y no se muestra. En los planos rápidos, $d(A^f, cal(P))^2 approx d(A^f, cal(P) + cal(S))^2$, pues la componente simbólica es casi nula.],
) <fig:plane-behavior>

La @fig:plane-behavior confirma este análisis. Se observa que las 3 distancias quedan dentro de sus intervalos y, en los planos lentos y rápidos, $P_h^f$ coincide con su aproximación (@fig:plane-behavior a, b). Además, $b_h^f$ está en el vértice simbólico en los planos lentos; en los planos de transición, la componente simbólica cede su lugar a la posicional y a la interacción, y en los rápidos $b_h^f$ queda en la arista posicional-interacción, donde se mantiene (@fig:plane-behavior c). En los planos rápidos, el ratio posicional es mayor que $frac(1, 2)$, es decir, la varianza que depende de la posición domina a la que depende del símbolo ($d(A^f, cal(S)) > d(A^f, cal(P))$, @prop:distance-to-pure), mientras que en los lentos ocurre lo contrario. Asimismo, en los planos rápidos el reparto entre la componente posicional y la interacción varía entre cabezales, tal como predice la aproximación anterior, donde el reparto depende de cuánto comparten una dirección las keys de cada cabezal. Todo este análisis permite concluir que, al menos para los modelos estudiados y salvo el margen de la pseudovarianza, el comportamiento de un plano queda determinado por los estadísticos $abs(tilde(w)^f)^2$, $sigma_(w,f)^2$ y $sigma_(zeta,f)^2$.

Notar que, en los planos rápidos, la interacción toma cerca de un tercio de la varianza del plano (@fig:plane-behavior c y @fig:plane-bounds d), mientras que los cabezales completos son casi aditivos (@fig:simplex). Lo primero es esperable: en un plano rápido la componente simbólica desaparece y la dispersión de las keys, $sigma_(w,f)^2$, pasa a la interacción, pues las fases la rotan de forma distinta en cada posición ($Var_(i,j) (epsilon_(i j)^f) approx frac(1, 2) sigma_(w,f)^2$). Sin embargo, esto no contradice que los cabezales sean casi aditivos, por 2 razones. Primero, la @fig:plane-behavior da el mismo peso a cada plano, mientras que el comportamiento de un cabezal pondera cada plano según su varianza (@prop:plane-aggregation, ítem 3), y en contextos cortos la mayoría de los planos son lentos o de transición, con poca interacción. Segundo, las interacciones de planos distintos casi no se correlacionan (sus covarianzas están acotadas por $sigma_(w,f) sigma_(w,g) m_(f g)$, que es pequeño fuera de los planos de transición vecinos, @sec:aggregated-behavior), de modo que al sumarlas no se refuerzan, mientras que las componentes simbólicas de los planos lentos sí pueden reforzarse, pues su cota, $sigma_(w,f) sigma_(w,g) abs(tilde(zeta)^f) abs(tilde(zeta)^g)$, no se anula.

*Cabezales posicionales y planos rápidos.* Por el @cor:plane-bounds, la varianza posicional de un plano es a lo sumo $abs(tilde(w)^f)^2 sigma_(zeta,f)^2$, así que una varianza posicional alta exige un plano rápido ($sigma_(zeta,f)^2$ grande) y keys que compartan una dirección ($abs(tilde(w)^f)^2$ grande). Esto explica que los cabezales posicionales usen los planos rápidos, como observan #cite(<barbero2025round>, form: "prose") (@sec:prior-barbero) y como se mide en los modelos (@fig:plane-behavior). Además, los autores construyen cabezales cuyo logit depende solo de la distancia y es máximo en el mismo token o en el anterior, que son posicionales puros. El máximo en el token anterior resuelve `shift` con $u_0=1$ (@prop:pure-tasks, ítem 1). El propio token queda fuera del contexto de esa tarea.

*Proyecciones colineales.* Las filas colineales de #cite(<chen2024what>, form: "prose") (@sec:prior-chen) significan que la key del plano recorre una recta: $k^f (x) = b^f + a_K (x) v_K^f$ para todo $x in RR^(d_"model")$, con $b^f, v_K^f in CC$ fijos ($b^f$ es el sesgo de la key, nulo en los modelos sin sesgos) y $a_K (x) := r^top x in RR$ para un $r in RR^(d_"model")$.

#corollary[factores simbólicos colineales][Si $k^f (x) = b^f + a_K (x) v_K^f$ para todo $x$, con $b^f, v_K^f in CC$ y $a_K (x) in RR$, entonces, con $u^f := q^f overline(v_K^f)$ y $circle(a)_i := a_K (x_i) - EE_t [a_K (x_t)]$:
  $
    circle(w)_i^f = circle(a)_i u^f, quad s_i^f + epsilon_(i j)^f = circle(a)_i Re[u^f zeta_j^f], quad abs(gamma_w^f) = sigma_(w,f)^2.
  $] <cor:collinear-factors>

Es decir, la parte del logit del plano que varía entre símbolos es, para todo símbolo, un mismo perfil sobre las posiciones, $j |-> Re[u^f zeta_j^f]$, multiplicado por el escalar $circle(a)_i$: las posiciones que favorece son las mismas para todos los símbolos con $circle(a)_i > 0$ y las opuestas para los de $circle(a)_i < 0$. Esa es la forma exacta de su observación de que la dirección no depende de la entrada, pues la forma del perfil la fijan los pesos y la rotación, y el símbolo solo fija su escala y su signo. En términos de la @prop:pseudovariance-pca, la colinealidad es el extremo $abs(gamma_w^f) = sigma_(w,f)^2$, en que los factores simbólicos quedan sobre una recta. Lo que la colinealidad no fija es si el plano es posicional o de interacción, lo que depende de $abs(tilde(w)^f)^2$ frente a $sigma_(w,f)^2$ y de la dispersión de las fases (@cor:plane-bounds).

Por último, el ítem 1 de la @prop:behavior-bounds traduce estas exigencias en distancias a matrices puras. La distancia a las matrices posicionales está acotada por la dispersión de las keys, $d(A^f, cal(P))^2 <= sigma_(w,f)^2$, de modo que un plano cuyas keys apenas varían está cerca de un plano posicional, independientemente de su frecuencia. En cambio, la distancia a las matrices simbólicas, $d(A^f, cal(S))^2 <= EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2$, es pequeña en un plano lento, independientemente de sus keys. Esta segunda cota depende de las keys solo a través de su norma, $EE_i [abs(w_i^f)^2]$, y de la rotación solo a través de $sigma_(zeta,f)^2$, por lo que sirve como un proxy, barato de calcular, de cuánta posición puede llevar un plano (@sec:plane-selection).

=== Longitud del contexto <sec:context-length>

La longitud del contexto lleva planos de un régimen al otro (ver las filas de la @fig:phase-moments). Para medir cuánta dependencia de la posición gana un plano debido a esto, hace falta una unidad que la rotación no cambie. Notar que la varianza total del plano no sirve (al rotar más, la componente simbólica cede su varianza a la posicional y a la interacción, y el total cambia).

La unidad natural es el presupuesto del plano, $EE_i [abs(w_i^f)^2]$ (@sec:statistics), que no depende de la rotación y acota la suma de las varianzas de las componentes (@eq:budget-bound). Luego, la *fracción posicional del presupuesto*, $Phi^f := frac(d(A^f, cal(S))^2, EE_i [abs(w_i^f)^2]) in [0, 1]$, es la parte de ese presupuesto que depende de la posición, donde $d(A^f, cal(S))^2 = Var_j (p_j^f) + Var_(i,j) (epsilon_(i j)^f)$. Se define solo si el presupuesto es positivo, pues si es nulo, $w_i^f = 0$ para todo $i$, de modo que $A^f = 0$ y el plano no aporta a ninguna componente. El siguiente corolario determina $Phi^f$, salvo un margen, en función solo de la frecuencia $theta_f$ y de la longitud del contexto $T$:

#corollary[dependencia de la longitud del contexto][Sea $f in [F]$ un plano de frecuencia $theta_f in (0, pi)$ con $EE_i [abs(w_i^f)^2] > 0$. Entonces:
  $
    abs(Phi^f - frac(1, 2) sigma_(zeta,f)^2) <= frac(1, 2) abs(gamma_zeta^f).
  $
  En particular:
  + *Contextos cortos.* $Phi^f < frac(pi^2, 3) v_(T-1) (theta_f)^2$.
  + *Contextos largos.* $Phi^f -> frac(1, 2)$ cuando $T -> infinity$.
] <cor:context-length>

Notar que la cota principal del corolario es la de $d(A^f, cal(S))^2$ en la @prop:behavior-bounds, ítem 1, dividida por el presupuesto, es decir, la varianza dependiente de la posición es casi la mitad de su cota, $EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2$. Además, el corolario separa lo que el modelo aprendió de lo que fija la rotación, pues $d(A^f, cal(S))^2 = EE_i [abs(w_i^f)^2] dot Phi^f$, donde el presupuesto depende solo de los pesos y de la entrada, y $Phi^f$ es, salvo un margen, $frac(1, 2) sigma_(zeta,f)^2$, que depende solo de $theta_f$ y de $T$. Las keys solo pueden mover $Phi^f$ dentro de ese margen, de ancho $abs(gamma_zeta^f)$, que es grande solo en los planos de transición, cerca de media vuelta (@sec:statistics). Por lo tanto, los 2 extremos se pueden leer de la siguiente forma:
- *Plano lento.* Todas las posiciones rotan casi lo mismo, de modo que mover un símbolo de lugar apenas cambia su logit. Con una décima de vuelta sobre el contexto ($v_(T-1) (theta_f) = 0.1$), $Phi^f$ es menor que 0.033.
- *Plano rápido.* Las fases se reparten por todo el círculo, $sigma_(zeta,f)^2 -> 1$, y $Phi^f$ tiende a $frac(1, 2)$. No tiende a 1 porque el logit es una parte real#footnote[La parte real de un número complejo que gira lleva, en promedio, la mitad de su energía.].
Como $sigma_(zeta,f)^2$ tiende a 1 al crecer $T$, aunque puede oscilar, un mismo plano, con los mismos pesos, pasa de lento a rápido al alargarse el contexto y gana espacio para la posición. Esta propiedad se usa en la @sec:long-contexts (para el ratio posicional) y en la @sec:transport (para la longitud de calibración de la selección de planos).

*Norma de un plano.* #cite(<barbero2025round>, form: "prose") (@sec:prior-barbero) miden el uso de un plano por su norma media, $EE_i [abs(w_i^f)] = abs(q^f) EE_i [abs(k^f (x_i))]$, cuyo cuadrado es a lo sumo el presupuesto $EE_i [abs(w_i^f)^2]$, que acota la suma de las varianzas del plano (@eq:budget-bound). La parte de ese presupuesto que depende de la posición es $Phi^f$, que la rotación fija salvo un margen: la norma dice cuánto puede pesar un plano, pero no qué componente lleva. En un plano lento, $Phi^f < frac(pi^2, 3) v_(T-1) (theta_f)^2$ (@cor:context-length, ítem 1), las varianzas posicional y de interacción son a lo sumo $abs(tilde(w)^f)^2 sigma_(zeta,f)^2$ y $sigma_(w,f)^2 sigma_(zeta,f)^2$ (@cor:plane-bounds), con $sigma_(zeta,f)^2 approx 0$, y si además sus factores simbólicos varían, su comportamiento es simbólico (@prop:behavior-bounds), como se mide en los modelos (@fig:plane-bounds d). Así, una norma alta en los planos lentos es presupuesto que no puede depender de la posición (como $Phi^f <= sigma_(zeta,f)^2 < 0.1$ por la @prop:behavior-bounds, ítem 1, menos de un 10% de él depende de ella, cualquiera sea la norma), lo que es una versión formal de la conjetura de #cite(<barbero2025round>, form: "prose") de que esos planos son canales semánticos, válida mientras el plano dé pocas vueltas sobre el contexto. Su resultado de que un solo plano no sostiene la atención sobre un objetivo en contextos largos corresponde, en los logits, al @cor:context-length, ítem 2, pues, al crecer el contexto, todo plano que rota se vuelve rápido y la mitad de su presupuesto pasa a depender de la posición.

*Forma matricial.* El @cor:context-length admite una lectura geométrica más directa. Identificando cada número complejo con un vector de $RR^2$, el logit del plano es un producto interno: con $u_i := (Re[w_i^f], -Im[w_i^f])^top in RR^2$ y $z_j := (cos((T - j) theta_f), sin((T - j) theta_f))^top in RR^2$, se tiene $A^f_(i j) = Re[w_i^f zeta_j^f] = u_i^top z_j$.

#proposition[forma matricial de la dependencia posicional][Para todo plano $f in [F]$, sean $M^f := EE_i [u_i u_i^top] in cal(M)_2(RR)$ el segundo momento de los factores simbólicos y $Sigma^f := EE_j [(z_j - tilde(z)) (z_j - tilde(z))^top] in cal(M)_2(RR)$ la covarianza de las fases, con $tilde(z) := EE_j [z_j]$. Entonces:
  + *Traza.* $d(A^f, cal(S))^2 = tr(M^f Sigma^f)$, con $tr(M^f) = EE_i [abs(w_i^f)^2]$ y $tr(Sigma^f) = sigma_(zeta,f)^2$.
  + *Espectro de las fases.* Los valores propios de $Sigma^f$ son $frac(1, 2) (sigma_(zeta,f)^2 plus.minus abs(gamma_zeta^f))$.
  + *Banda.* En consecuencia,
    $
      frac(1, 2) (sigma_(zeta,f)^2 - abs(gamma_zeta^f)) EE_i [abs(w_i^f)^2] <= d(A^f, cal(S))^2 <= frac(1, 2) (sigma_(zeta,f)^2 + abs(gamma_zeta^f)) EE_i [abs(w_i^f)^2],
    $
    que es la cota del @cor:context-length.
] <prop:trace-form>

La @prop:trace-form separa por completo lo que aprendió el modelo de lo que fija la rotación. $M^f$ describe los factores simbólicos del plano vistos como vectores de $RR^2$; su traza es la energía de los factores simbólicos (el presupuesto) y sus vectores propios, las direcciones en que esa energía se concentra. $Sigma^f$ describe las fases; su traza es su dispersión alrededor del centro de masa, $sigma_(zeta,f)^2$, y sus vectores propios, las direcciones de esa dispersión (@prop:pseudovariance-pca). La dependencia posicional es su producto interno, $tr(M^f Sigma^f)$: es grande cuando las keys tienen energía en las direcciones en que las fases se dispersan. En un plano lento, $Sigma^f approx 0$ y la dependencia posicional es casi nula, cualesquiera sean las keys; en uno rápido, las fases se reparten por todo el círculo, $Sigma^f approx frac(1, 2) I$, y la dependencia posicional es casi la mitad del presupuesto, cualquiera sea la orientación de las keys. Solo en los planos de transición, donde la nube de fases es alargada, la orientación de las keys respecto de la de las fases mueve $d(A^f, cal(S))^2$ dentro de la banda. Además, la dependencia posicional de un plano se calcula con 2 matrices de $2 times 2$, sin construir la matriz contrafactual de $(T - 1) times (T - 1)$.

*Reescalado de Llama 3.* Los modelos Llama 3 reescalan las frecuencias de los planos lentos para permitir contextos más largos. Más precisamente, si $theta_f^0 := beta^(-frac(f-1, F))$ son las frecuencias originales (@sec:attention) y $T_"orig"$ es el largo del contexto en el preentrenamiento, los planos que dan menos de $omega_"low"$ vueltas en $T_"orig"$ posiciones ($T_"orig" frac(theta_f^0, 2 pi) < omega_"low"$) usan la frecuencia $frac(theta_f^0, Z)$, los que dan más de $omega_"high"$ conservan $theta_f^0$, y en los demás $theta_f^0$ se multiplica por un factor que crece linealmente con las vueltas, de $frac(1, Z)$ a 1#footnote[Los 3 modelos Llama considerados usan $T_"orig" = 8192$, $omega_"low" = 1$ y $omega_"high" = 4$, con $Z = 8$ en `Llama-3.1-8B` y $Z = 32$ en `Llama-3.2-1B` y `Llama-3.2-3B` @meta2024llamamodels.]. La @prop:phase-moments justifica la forma de este reescalado, es decir, la de NTK-by-parts @peng2023yarn. Para frecuencias pequeñas, los estadísticos de fase de un plano dependen de $theta_f$ y de $T$ casi solo a través de sus vueltas, $v_(T-1) (theta_f)$, así que, con la frecuencia $frac(theta_f, Z)$ y $Z (T - 1)$ posiciones, coinciden con los de $theta_f$ y $T - 1$ posiciones, salvo errores de orden $theta_f$. Así, dividir por $Z$ la frecuencia de un plano lento conserva, en un contexto $Z$ veces más largo, los estadísticos de fase que tenía en el preentrenamiento y, con ellos, para las mismas keys, sus componentes (@prop:plane-closed-forms) y su fracción posicional del presupuesto. Sin el reescalado, en cambio, un plano de menos de una vuelta en $T_"orig"$ posiciones se volvería rápido, y su presupuesto pasaría de la componente simbólica a la posicional y a la interacción. Los planos rápidos no necesitan el reescalado: en contextos de miles de tokens, un plano con al menos una vuelta tiene $sigma_(zeta,f)^2 >= 0.95$ y, por el @cor:context-length, $Phi^f in [0.43, 0.55]$, y uno con al menos 4 vueltas, $Phi^f in [0.48, 0.52]$, de modo que alargar el contexto apenas cambia su fracción posicional. Esto coincide con la regla de Llama 3, que divide por $Z$ la frecuencia de los planos de menos de $omega_"low" = 1$ vuelta y conserva los de más de $omega_"high" = 4$. La teoría no fija, en cambio, los valores de $Z$, $omega_"low"$ y $omega_"high"$.

*Fracción posicional del presupuesto en los modelos.* En una tarea $D$, $Phi^f (D)$ se calcula con $d(A^f, cal(S))^2$ y el presupuesto promediados sobre los prompts de $D$ y los cabezales de $cal(H)(D)$ (@sec:models). Si los prompts de $D$ tienen la misma longitud, $Phi^f (D)$ cumple también la cota del @cor:context-length. Si no, la cumple con cada extremo del intervalo promediado sobre los prompts, ponderado por el presupuesto de cada prompt (promediado sobre los cabezales de $cal(H)(D)$), pues la cota de cada prompt se multiplica por su presupuesto antes de promediar. En las tareas con $N in {4096, 16384}$ de los 7 modelos, todos los planos la cumplen, salvo errores numéricos menores que $10^(-7)$. Al crecer el contexto, cada plano avanza por el intervalo del corolario y su presupuesto pasa de la componente simbólica a la posicional (@fig:budget a). Además, $Phi^f (D)$ pocas veces supera $frac(1, 2)$: los planos de muchas vueltas quedan en $frac(1, 2)$, y solo lo superan en más de 0.005 algunos planos de entre 0.9 y 2.1 vueltas, donde el margen es más ancho (@fig:budget b). De este modo, se concluye que la varianza dependiente de la posición de los planos entrenados es la fracción del presupuesto que fija la rotación, y que las keys solo la mueven dentro del margen permitido por la pseudovarianza.

#figure(
  image("/experiments/01_measure/figures/budget_share.pdf"),
  caption: [El @cor:context-length en los planos medidos. (a) Seis planos de `Qwen2.5-7B` en `category`$(N)$, con $N in {4096, 16384}$: cada barra reparte el presupuesto del plano entre sus 3 varianzas y el resto (la constante al cuadrado y lo que se pierde al tomar la parte real), de modo que la parte posicional más la de interacción es $Phi^f (D)$. Bajo cada barra, el intervalo $frac(1, 2) (sigma_(zeta,f)^2 plus.minus abs(gamma_zeta^f))$ en que el corolario predice $Phi^f$, calculado solo con $theta_f$ y $T$. (b) $Phi^f (D)$ de cada plano en función de sus vueltas sobre el contexto, en las tareas con $N in {4096, 16384}$ de los 7 modelos, con el intervalo del corolario (sombreado), la cota de contextos cortos (discontinua) y el límite $frac(1, 2)$ (punteada).],
) <fig:budget>

== Agregaciones sobre un cabezal <sec:head-aggregation>

En todos los límites de esta sección, el número de planos $F in NN$ y las frecuencias $theta_f in (0, pi)$ están fijos cuando $T -> infinity$ (se excluye $theta_f = 0$, pues un plano sin rotación no se vuelve rápido al crecer el contexto).

=== Comportamiento agregado <sec:aggregated-behavior>

Por la @eq:rope-logit, la matriz contrafactual de un cabezal es la suma de las de sus planos, $A = frac(1, sqrt(d_h)) sum_f A^f$, y, como las componentes son lineales en la matriz, también se suman por planos (e.g., $p_j = frac(1, sqrt(d_h)) sum_f p_j^f$). Sin embargo, la varianza de una suma no es la suma de las varianzas, sino que incluye las covarianzas entre sumandos. Por ejemplo:
$
  Var_j (p_j) = frac(1, d_h) sum_(f, g in [F]) Cov_j (p_j^f, p_j^g),
$
y lo mismo para las demás componentes. Así, las distancias de un cabezal a las matrices posicionales y simbólicas son las sumas de las distancias de sus planos más unos términos cruzados entre planos distintos ($f != g$). Esta sección acota esos términos y muestra que se anulan en contextos largos, de modo que el comportamiento del cabezal queda determinado por el de sus planos de manera aditiva.

El siguiente resultado muestra que los términos de covarianza son despreciables en contextos largos:

#proposition[agregación sobre planos][Para cada plano $f in [F]$, sea $Lambda^f := d(A^f, cal(S))^2 + d(A^f, cal(P))^2$, con $Lambda := sum_(f=1)^F Lambda^f$, y sea $m_(f g) := frac(1, 2) (abs(EE_j [circle(zeta)_j^f overline(circle(zeta)_j^g)]) + abs(EE_j [circle(zeta)_j^f circle(zeta)_j^g])) <= sigma_(zeta,f) sigma_(zeta,g)$ (que depende solo de $theta_f$, $theta_g$ y $T$) para cada par de planos $f, g in [F]$ distintos ($f != g$). Entonces:
  + *Covarianzas entre planos.*
    $
      abs(Cov_j (p_j^f, p_j^g)) <= abs(tilde(w)^f) abs(tilde(w)^g) m_(f g), quad abs(Cov_i (s_i^f, s_i^g)) <= sigma_(w,f) sigma_(w,g) abs(tilde(zeta)^f) abs(tilde(zeta)^g), quad abs(Cov_(i,j) (epsilon_(i j)^f, epsilon_(i j)^g)) <= sigma_(w,f) sigma_(w,g) m_(f g).
    $
  + *Contextos largos.* Si $theta_f != theta_g$, entonces $m_(f g) -> 0$ cuando $T -> infinity$. En particular, si las frecuencias son distintas dos a dos y $abs(tilde(w)^f)$ y $sigma_(w,f)^2$ se mantienen acotados en todo plano $f in [F]$, entonces:
    $
      d(A, cal(S))^2 - frac(1, d_h) sum_(f=1)^F d(A^f, cal(S))^2 -> 0, quad d(A, cal(P))^2 - frac(1, d_h) sum_(f=1)^F d(A^f, cal(P))^2 -> 0.
    $
  + *Ratio del cabezal.* Si $Lambda > 0$ y no hay términos cruzados#footnote[Es decir, $d(A, cal(S))^2 = frac(1, d_h) sum_f d(A^f, cal(S))^2$ y $d(A, cal(P))^2 = frac(1, d_h) sum_f d(A^f, cal(P))^2$.], entonces $P_h$ es el promedio de los ratios de los planos ponderado por $Lambda^f$:
    $
      P_h = sum_(f : Lambda^f > 0) frac(Lambda^f, Lambda) P_h^f.
    $
] <prop:plane-aggregation>

La @fig:aggregation a, b muestra el módulo de la covarianza $abs(EE_j [circle(zeta)_j^f overline(circle(zeta)_j^g)])$ entre pares de planos $f, g in [F]$, con los planos ordenados del más rápido al más lento. La diagonal es $sigma_(zeta,f)^2$, que es cercana a 1 en los planos rápidos y a 0 en los lentos. Fuera de la diagonal, la covarianza es casi nula entre planos rápidos, pues sus fases dejan de estar correlacionadas, y entre planos lentos, cuyas fases apenas se desvían de su centro de masa. Solo queda una zona brillante cerca de la diagonal en los planos de transición, cuyas frecuencias vecinas son tan parecidas que sus fases siguen correlacionadas. Por eso, el ítem 2 es un límite para frecuencias fijas y distintas, y no implica que los términos cruzados sean pequeños en un largo dado, pues 2 planos de frecuencias cercanas pueden mantener fases muy correlacionadas.

#figure(
  image("/experiments/01_measure/figures/aggregation_real.pdf"),
  caption: [(a, b) El módulo de la covarianza de las fases de 2 planos, $abs(EE_j [circle(zeta)_j^f overline(circle(zeta)_j^g)])$, con las frecuencias de `Qwen2.5-7B` ordenadas de rápida a lenta, en `text`$(1024)$ y en `successor`$(16384)$. La diagonal corresponde a $sigma_(zeta,f)^2$, y las líneas discontinuas separan los planos rápidos, los de transición y los lentos. (c) Las distribuciones de $Theta_S$ y $Theta_P$ sobre los cabezales no sink de los 7 modelos, por longitud media de los prompts, con su mediana (punto) y sus cuartiles (barra).],
) <fig:aggregation>

*Agregación en los modelos.* Para medir el tamaño de los términos cruzados, se usan las tareas $D$ de la @sec:task-definitions. Para un cabezal $h in cal(H)(D)$, se comparan sus 2 distancias con las sumas de las de sus planos mediante los cocientes
$
  Theta_S (h, D) := frac(d(A, cal(S))^2 (D), frac(1, d_h) sum_(f=1)^F d(A^f, cal(S))^2 (D)), quad Theta_P (h, D) := frac(d(A, cal(P))^2 (D), frac(1, d_h) sum_(f=1)^F d(A^f, cal(P))^2 (D)),
$
que valen 1 si no hay términos cruzados. La @fig:aggregation c muestra que, en la distancia a las matrices simbólicas, los términos cruzados se anulan al crecer el contexto. En cambio, en la distancia a las matrices posicionales, los términos cruzados son pequeños en todas las longitudes, pero no se anulan. La cola de $Theta_S$ viene de los planos de transición, cuyas fases siguen correlacionadas aun con $N = 16384$ (@fig:aggregation a, b). Los términos cruzados de $Theta_P$ vienen sobre todo de la componente simbólica, que está casi toda en los planos lentos (@fig:plane-bounds d), donde $abs(tilde(zeta)^f) approx 1$, de modo que su cota $sigma_(w,f) sigma_(w,g) abs(tilde(zeta)^f) abs(tilde(zeta)^g)$ (@prop:plane-aggregation, ítem 1) no se anula hasta que esos planos se vuelvan rápidos. Se concluye que, como predice la @prop:plane-aggregation, ítem 2, los términos cruzados de la distancia a las matrices simbólicas se anulan al crecer el contexto, y que los de la distancia a las matrices posicionales solo se anulan cuando los planos lentos se vuelven rápidos.

=== Comportamiento en contextos largos <sec:long-contexts>

Al crecer el contexto, todos los planos terminan siendo rápidos (@sec:context-length). El siguiente corolario da una aproximación asintótica para los ratios de un plano y los de un cabezal en ese régimen.

#corollary[ratio posicional en contextos largos][Supóngase que, para todo plano $f in [F]$, $abs(tilde(w)^f)$ y $sigma_(w,f)^2$ se mantienen acotados cuando $T -> infinity$.
  + *Un plano.* Si existe $c > 0$ tal que $sigma_(w,f)^2 >= c$ para todo $T$, entonces
    $
      b_h^f - frac((abs(tilde(w)^f)^2, 0, sigma_(w,f)^2), abs(tilde(w)^f)^2 + sigma_(w,f)^2) -> 0.
    $
    En particular, los ratios del plano cumplen
    $
      P_h^f - frac(abs(tilde(w)^f)^2 + sigma_(w,f)^2, abs(tilde(w)^f)^2 + 2 sigma_(w,f)^2) -> 0, quad S_h^f - frac(sigma_(w,f)^2, abs(tilde(w)^f)^2 + 2 sigma_(w,f)^2) -> 0,
    $
    y el cociente que aproxima a $P_h^f$ está en $[frac(1, 2), 1)$. Vale $frac(1, 2)$ si $tilde(w)^f = 0$ y se acerca a 1 cuanto más domina $abs(tilde(w)^f)^2$ sobre $sigma_(w,f)^2$.
  + *Un cabezal.* Si las frecuencias de los planos son distintas y existe $c > 0$ tal que $sum_(f=1)^F (abs(tilde(w)^f)^2 + sigma_(w,f)^2) >= c$ para todo $T$, entonces
    $
      b_h - frac((sum_(f=1)^F abs(tilde(w)^f)^2, 0, sum_(f=1)^F sigma_(w,f)^2), sum_(f=1)^F (abs(tilde(w)^f)^2 + sigma_(w,f)^2)) -> 0.
    $
    En particular,
    $
      P_h - frac(sum_(f=1)^F (abs(tilde(w)^f)^2 + sigma_(w,f)^2), sum_(f=1)^F (abs(tilde(w)^f)^2 + 2 sigma_(w,f)^2)) -> 0, quad S_h - frac(sum_(f=1)^F sigma_(w,f)^2, sum_(f=1)^F (abs(tilde(w)^f)^2 + 2 sigma_(w,f)^2)) -> 0,
    $
    y el cociente que aproxima a $P_h$ está en $[frac(1, 2), 1]$: vale 1 si $sigma_(w,f)^2 = 0$ en todo plano y $frac(1, 2)$ si $tilde(w)^f = 0$ en todo plano.
] <cor:long-contexts>

Los cocientes pueden variar con $T$. Si los momentos simbólicos convergen, los ratios también convergen. Notar que un plano lento tiene un ratio posicional cercano a 0, salvo que su distancia a las matrices posicionales también sea pequeña (@prop:behavior-bounds, ítem 2). Al crecer el contexto, el plano se vuelve rápido y pierde su componente simbólica, pues $s_i^f = Re[circle(w)_i^f tilde(zeta)^f]$ y $abs(tilde(zeta)^f) -> 0$. Su ratio queda entonces fijado solo por el reparto de sus keys entre lo común ($abs(tilde(w)^f)^2$) y lo propio ($sigma_(w,f)^2$).

En la @fig:long-contexts se muestra que, en las tareas con $N in {4096, 16384}$, el ratio posicional $P_h^f$ de cada plano rápido ($sigma_(zeta,f)^2 > 0.9$) de cada cabezal de $cal(H)(D)$ ya se aproxima al cociente del @cor:long-contexts, ítem 1, ambos calculados con las varianzas promediadas sobre los prompts. Por otro lado, el cociente del ítem 2 es el promedio de los cocientes por plano con presupuesto positivo, ponderado por $abs(tilde(w)^f)^2 + 2 sigma_(w,f)^2$, que en contextos largos es el doble del peso $Lambda^f$ de la @prop:plane-aggregation, ítem 3. Como cada cociente es al menos $frac(1, 2)$, todo valor de acumulación de $P_h$ es al menos $frac(1, 2)$ bajo las hipótesis del ítem 2, aunque sus keys no cambien. Es decir, parte del aumento del ratio al crecer el contexto se debe a la geometría de las fases y no a un cambio de las keys. Por eso no conviene comparar $P_h$ entre longitudes distintas (es el motivo por el cual la @sec:consistency calcula sus indicadores entre las tareas de un mismo largo $N$). Notar que el ítem 2 exige que todo plano sea rápido, lo que con $N = 16384$ aún no ocurre con los planos lentos (@fig:phase-moments).

#figure(
  image("/experiments/01_measure/figures/long_contexts.pdf"),
  caption: [La diferencia absoluta entre el ratio $P_h^f$ de cada plano y su límite con momentos simbólicos fijos del @cor:long-contexts, ítem 1 (un punto por plano, tarea y modelo, con la mediana sobre los cabezales de $cal(H)(D)$), en función de las vueltas del plano, $v_(T-1) (theta_f)$, en las tareas con $N in {4096, 16384}$ de los 7 modelos, con su mediana por intervalos en cada longitud, sobre todos los cabezales y planos (un color por modelo) y las zonas de planos lentos y rápidos con $N = 4096$.],
) <fig:long-contexts>

=== Expresividad de un cabezal RoPE <sec:expressivity>

Las frecuencias de RoPE suelen fijarse con la regla geométrica de la @sec:attention. Si, en cambio, se eligen libremente y las keys son funciones cualesquiera del símbolo, RoPE puede representar cualquier función de logit, pues basta un plano por cada frecuencia armónica del contexto.

#proposition[RoPE armónico][Sea $L_0 : RR^(d_"model") times [T-1] -> RR$ una función cualquiera de los símbolos y de las posiciones. Existe un cabezal de RoPE con $F = floor(frac(T - 1, 2)) + 1$ planos, de frecuencias $theta_f := frac(2 pi (f - 1), T - 1) in [0, pi]$#footnote[Si $T - 1$ es par, el último plano tiene $theta_f = pi$, fuera del rango $[0, pi)$ de la @sec:attention. Este resultado no usa los de la @sec:plane, que suponen $theta_f < pi$.], query fija y keys $k^f : RR^(d_"model") -> CC$ que son funciones cualesquiera del símbolo (no necesariamente de la forma $k(x) = W_K x$ de la @sec:attention) tal que $L_"RoPE" (x_T, T, x, j) = L_0 (x, j)$ para todo $x in RR^(d_"model")$ y $j in [T-1]$.

  En particular, toda tarea pura (@def:pure-task) la resuelve un cabezal de RoPE en su vértice.] <prop:harmonic-rope>

La @fig:harmonic muestra un ejemplo de este cabezal. Notar que el resultado es para una query fija, en la posición $T$, y sobre las posiciones del contexto, como en toda la @sec:pure-tasks. Las keys tampoco son las de la @sec:attention. Con keys lineales, $k(x) = W_K x$, el logit en cada posición $j$ es una función afín de $x$ (lineal salvo el sesgo) y no puede ser, e.g., $norm(x)^2$, mientras que en el cabezal aislado de la @sec:pure-tasks cada símbolo de un vocabulario finito tiene una key propia, como exige el resultado. Además, este resultado dice qué puede representar RoPE con frecuencias armónicas, no qué representa un modelo, cuyas frecuencias, $beta^(-frac(f-1, F))$, no son armónicas del contexto. Su uso en este documento es garantizar que toda tarea pura la resuelve un cabezal de RoPE en su vértice, y por eso la @sec:pure-tasks entrena también con las frecuencias armónicas (en progresión aritmética): con ellas, la solución pura existe, y el entrenamiento la encuentra. Por último, el resultado es una versión exacta, para una query fija, de la @prop:han-approximation, con solo $floor(frac(T - 1, 2)) + 1$ planos de frecuencias armónicas.

#figure(
  image("/docs/figures/harmonic_rope.pdf"),
  caption: [La @prop:harmonic-rope en un logit $L_0$ al azar, sobre 6 símbolos y $T - 1 = 10$ posiciones. (a) La tabla de $L_0$, con una fila por símbolo y una columna por posición, y su primera fila marcada. (b) La contribución de cada uno de los 6 planos armónicos, $f in [6]$, a esa tabla: su suma reproduce $L_0$, y el plano $f = 1$, que no rota, aporta una constante por símbolo. (c) En la fila marcada, la contribución de cada plano en función de la posición, una sinusoide de frecuencia $theta_f$ (finas, con los colores de (b)), y su suma (gruesa), que pasa por los valores de $L_0$ (puntos).],
) <fig:harmonic>

= Supresión de la rotación <sec:removal>

Esta sección aplica la teoría a quitar la rotación de algunos planos de cada cabezal (partial RoPE), o de cabezales y capas enteros. La @sec:removal-cost explica para qué sirve esta edición, da en forma cerrada lo que cuesta en los logits contrafactuales y describe cómo se evalúa, y las secciones @sec:plane-selection[] y @sec:heads-layers[] ponen a prueba esa teoría con las intervenciones mismas. Cada análisis deriva de un enunciado una predicción sobre qué quitar o cuánto daña quitarlo, y la contrasta con la pérdida del modelo editado y con las reglas publicadas que hacen la misma elección. Notar que el costo es exacto en los logits, pero su relación con la pérdida es empírica, por lo que las predicciones que no se cumplen se indican donde fallan. Además, el costo es exacto con los vectores $x_t$ que recibe cada cabezal fijos; al editar varias capas a la vez, los vectores de las capas posteriores cambian, de modo que el costo sumado sobre las capas es una predicción y no una identidad. Las que se cumplen dan además 2 herramientas: un puntaje barato para elegir planos, que se transporta entre longitudes, y un reparto de la rotación entre las capas, implementable en multi-head latent attention (MLA) @deepseek2024v2, que sin entrenamiento pierde menos que la regla publicada más fuerte en la mayoría de los casos.

== Costo de quitar la rotación <sec:removal-cost>

=== Motivación <sec:motivation>

Quitar la rotación de un plano hace que su parte del logit deje de depender de la posición. Esto tiene 2 usos: reducir la memoria que ocupa un modelo al generar texto, y mejorar su comportamiento en contextos más largos que los de su entrenamiento.

*Comprimir la KV cache.* Al generar texto, cada cabezal guarda las keys $k(x_j)$ y los values de todos los tokens anteriores para no recalcularlos (KV caching), y esa memoria crece con el contexto. MLA la comprime factorizando la proyección de key, $W_K = W_"up" W_"down"$, con $W_"down" in cal(M)_(d_c, d_"model")(RR)$ compartida por todos los cabezales, $W_"up" in cal(M)_(d_h, d_c)(RR)$ propia de cada uno y $d_c$ mucho menor que la dimensión total de las keys y values de la capa. Así, la cache guarda solo el vector latente $W_"down" x_j in RR^(d_c)$ de cada token. Sin codificación posicional, el logit (sin el factor $frac(1, sqrt(d_h))$) es
$
  inner(q, k(x_j)) = inner(W_"up"^top q, W_"down" x_j),
$
de modo que basta calcular $W_"up"^top q$ una vez por query y multiplicarlo por los latentes guardados: las keys nunca se reconstruyen, pues $W_"up"$ queda absorbida en la query#footnote[Los values salen del mismo latente, $W_V = W_"up"^V W_"down"$, con $W_"up"^V in cal(M)_(d_h, d_c)(RR)$ propia de cada cabezal. La salida del cabezal, $sum_(t=0)^T alpha_t v(x_t)$ con $v(x_t) = W_V x_t$, pasa por la proyección de salida $W_O in cal(M)_(d_"model", d_h)(RR)$, y $W_O sum_(t=0)^T alpha_t W_V x_t = (W_O W_"up"^V) sum_(t=0)^T alpha_t W_"down" x_t$. Basta entonces promediar los latentes guardados con la atención y multiplicar el resultado por $W_O W_"up"^V$, calculada una sola vez: tampoco los values se reconstruyen.]. Con RoPE, en cambio, la query y la key se rotan antes del producto interno. Sea $Omega_u in cal(M)_(d_h)(RR)$ la matriz diagonal por bloques que rota cada plano $f$ en el ángulo $u theta_f$. La query de la posición $T$ se rota por $Omega_T$, la key de la posición $j$ por $Omega_j$, y como $Omega_j^top Omega_T = Omega_(T-j)$, el logit (@eq:rope-logit) es
$
  inner(Omega_T q, Omega_j k(x_j)) = inner(Omega_(T-j) q, W_"up" W_"down" x_j) = inner(W_"up"^top Omega_(T-j) q, W_"down" x_j).
$
El vector que multiplica al latente, $W_"up"^top Omega_(T-j) q$, depende ahora de la posición $j$ de la key, porque la rotación queda entre la query y $W_"up"$. Ya no basta un vector por query, sino que hace falta uno por cada key, y calcularlos cuesta lo mismo que reconstruir todas las keys en cada paso, justo el cálculo que la absorción evita. La solución es que solo algunos planos roten (partial RoPE). En un plano sin rotación, el bloque de $Omega_(T-j)$ es la identidad y su parte del logit se absorbe como antes, mientras que las pocas coordenadas que rotan se guardan aparte, sin comprimir, como en DeepSeek-V2 @deepseek2024v2. La posición no desaparece, sino que se concentra en esos pocos planos. Por eso, convertir a MLA un modelo preentrenado con RoPE obliga a quitar la rotación de la mayoría de sus planos, y la pregunta es de cuáles (@sec:plane-selection). Notar que quitar la rotación no reduce por sí solo la KV cache, sino que permite la absorción, y la memoria la ahorra la compresión de bajo rango, que este documento no estudia (@sec:finetune). Por lo tanto, la fracción de planos que conservan la rotación no es una tasa de compresión de la cache, y aquí no se miden ni la memoria ni la velocidad de generación.

*Contextos largos.* Los modelos con RoPE se degradan en contextos más largos que los de su entrenamiento @press2022train, donde los desfases superan a los vistos y sus planos lentos llegan a ángulos que el modelo nunca vio. Una capa sin rotación no tiene ese problema: su logit no depende de la distancia, así que puede recuperar un token lejano igual que uno cercano. Por eso, las arquitecturas híbridas alternan capas con RoPE, que dan la posición, y capas sin codificación posicional, que recuperan a cualquier distancia, y mejoran en contextos largos @yang2025rope. AdaRoPE @wang2026adarope aprende en el preentrenamiento frecuencias propias de cada cabezal, y DroPE @gelberg2025drope quita la rotación de todo un modelo preentrenado para extender su contexto. Aquí el objetivo no es ahorrar memoria, y la pregunta es qué cabezales o capas de un modelo preentrenado pueden perder la rotación con el menor daño (@sec:heads-layers).

En ambos casos, quitar la rotación elimina la dependencia de la posición que llevaba el plano, el cabezal o la capa, es decir, la parte de su matriz que miden las secciones anteriores, y además desplaza su parte simbólica (@sec:unrotated-planes). Las reglas publicadas eligen con puntajes heurísticos (normas, cambios de la atención); la teoría, en cambio, da el costo exacto de la edición en los logits, y de él sale la regla.

=== Planos sin rotación <sec:unrotated-planes>

Cuando un plano $f$ pierde su rotación, sus fases dejan de depender de la posición ($zeta_j^f = 1$), y su matriz pasa de $A^f$ a la matriz simbólica $(Re[w_i^f])_(i j)$. El siguiente resultado entrega en forma cerrada lo que cuesta esta edición.

#proposition[costo de quitar la rotación][Sea $cal(U) subset.eq [F]$ un conjunto de planos que pierden su rotación, y sea $A^(cal(U)) := frac(1, sqrt(d_h)) sum_(f in cal(U)) A^f$ la parte de $A$ asociada a ellos. Con esto, la nueva matriz contrafactual es
  $
    tilde(A)_(i j) := A_(i j) - A^(cal(U))_(i j) + frac(1, sqrt(d_h)) sum_(f in cal(U)) Re[w_i^f].
  $
  Sean $C(cal(U)) := EE_(i,j) [(A_(i j) - tilde(A)_(i j))^2]$ el costo de la edición, y, para cada plano $f$, $chi_i^f := Re[w_i^f (tilde(zeta)^f - 1)]$, con $chi_i := frac(1, sqrt(d_h)) sum_(f in cal(U)) chi_i^f$. Entonces:
  + *Descomposición.*
    $
      C(cal(U)) = d(A^(cal(U)), cal(S))^2 + EE_i [chi_i^2].
    $
  + *Un solo plano.* Si $cal(U) = {f}$,
    $
      d(A^(cal(U)), cal(S))^2 = frac(1, d_h) d(A^f, cal(S))^2, quad EE_i [chi_i^2] <= frac(1, d_h) EE_i [abs(w_i^f)^2] ((T - 1) theta_f)^2.
    $
  + *Varios planos.* Sea $Gamma in cal(M)_F (RR)$ la matriz simétrica de entradas
    $
      Gamma_(f g) := frac(1, d_h) (Cov_j (p_j^f, p_j^g) + Cov_(i,j) (epsilon_(i j)^f, epsilon_(i j)^g) + EE_i [chi_i^f chi_i^g]), quad f, g in [F].
    $
    Entonces $C(cal(U)) = sum_(f, g in cal(U)) Gamma_(f g)$ para todo $cal(U) subset.eq [F]$, y $Gamma_(f f) = C({f})$.
] <prop:removal-cost>

El ítem 1 separa el costo en 2 partes. La primera, $d(A^(cal(U)), cal(S))^2$, es la dependencia de la posición que la edición quita. La segunda, $EE_i [chi_i^2]$, es el costo de no reemplazar el plano por la matriz simbólica más cercana, sino por otra. En efecto, por la @prop:plane-closed-forms, la mejor aproximación simbólica de un plano le da al símbolo $i$ su logit promediado sobre las posiciones, $mu^f + s_i^f = Re[w_i^f tilde(zeta)^f]$, es decir, con la fase media $tilde(zeta)^f$. Quitar la rotación, en cambio, fija la fase en $zeta_j^f = 1$, la de desfase 0, y le da $Re[w_i^f]$. Así, $chi_i$ es la diferencia entre lo que le daría al símbolo $i$ la mejor aproximación simbólica y lo que le da la edición: un cambio constante en cada fila, que no altera la preferencia entre posiciones y que se calcula directamente con los factores simbólicos y $tilde(zeta)^f$ (@prop:phase-moments).

El ítem 2 acota ambos términos en un plano: el primero es a lo sumo $frac(1, d_h) EE_i [abs(w_i^f)^2] frac(((T - 1) theta_f)^2, 12)$ (@cor:context-length, ítem 1), y el segundo, a lo sumo $frac(1, d_h) EE_i [abs(w_i^f)^2] ((T - 1) theta_f)^2$. Ambos son pequeños en los planos más lentos, de modo que quitarles la rotación cuesta poco, y cada uno pasa a ser un canal simbólico exacto, pues $circle(zeta)^f = 0$ y $p^f = epsilon^f = 0$. Esta es la elección de p-RoPE, que quita la rotación de los planos más lentos (@sec:prior-barbero), y la @sec:plane-selection la compara con las demás. Sin embargo, $chi$ no es despreciable frente al primer término. En un plano lento, la fase media $tilde(zeta)^f = e^(iu T frac(theta_f, 2)) delta_(T-1) (theta_f)$ (@prop:phase-moments) se aleja de 1 en casi $frac(T theta_f, 2)$, mientras que $sigma_(zeta,f) approx frac(T theta_f, sqrt(12))$, así que ambos términos son del mismo orden (con factores simbólicos isótropos, $EE_i [(chi_i^f)^2]$ es casi el triple de $d(A^f, cal(S))^2$). En un plano rápido, $tilde(zeta)^f approx 0$ y $chi_i^f approx -Re[w_i^f]$, del orden de todo el presupuesto.

El ítem 3 dice que el costo de un conjunto de planos no es la suma de sus costos individuales, sino que incluye términos cruzados $Gamma_(f g)$ entre planos distintos, de modo que elegir qué planos pierden la rotación es un problema cuadrático. Sin embargo, ese problema se simplifica con 2 aproximaciones: despreciar $chi$, lo que subestima el costo de cada plano quitado, más en los lentos que en los rápidos, y despreciar los términos cruzados $Gamma_(f g)$ con $f != g$. Por el ítem 3, estos son las covarianzas entre planos de las componentes posicional y de interacción, que la @prop:plane-aggregation acota (ítem 1) y que se anulan en contextos largos (ítem 2), más un término que depende de $chi$. Con ambas aproximaciones, cada plano quitado aporta al costo su propia varianza dependiente de la posición, $frac(1, d_h) d(A^f, cal(S))^2$, independientemente de los demás. Así, para conservar la rotación en un número fijo de planos con el menor costo, basta conservarla en los planos de mayor $d(A^f, cal(S))^2$ y quitarla en el resto, sin buscar entre conjuntos de planos (aunque los puntajes requieren una calibración y ordenarlos, y la asignación por capa de la @sec:allocation añade un reparto voraz). Esta es la *regla de la varianza*, que la @sec:plane-selection compara con las reglas publicadas. Con solo la segunda aproximación, cada plano quitado aporta su costo exacto, $Gamma_(f f) = C({f})$, que incluye $chi$ y se calcula en forma cerrada con los mismos factores simbólicos y fases. Conservar la rotación en los planos de mayor $Gamma_(f f)$ es la *regla del costo*, y su diferencia con la regla de la varianza mide cuánto importa $chi$. Sin ninguna de las 2 aproximaciones, la *regla cuadrática* elige de forma voraz en cada cabezal KV: partiendo de $cal(U) = [F]$, devuelve en cada paso la rotación al plano $f in cal(U)$ que más reduce el costo, es decir, el de mayor $C(cal(U)) - C(cal(U) without {f}) = 2 sum_(g in cal(U)) Gamma_(f g) - Gamma_(f f)$. No es el mínimo del problema cuadrático, sino un reparto voraz, y su diferencia con la regla del costo mide cuánto importan los términos cruzados.

Con todos los planos, $cal(U) = [F]$ y $A^(cal(U)) = A$, de modo que el ítem 1 da el costo de un cabezal sin rotación, $C([F]) = d(A, cal(S))^2 + EE_i [chi_i^2]$: el numerador de $P_h$ más el corrimiento $chi$. El costo de una capa sin rotación es la suma de los de sus cabezales. Así, la regla del costo quita la rotación a los cabezales KV, o a las capas, de menor $C([F])$ sumado sobre sus cabezales de query, y la regla de la varianza, a los de menor $d(A, cal(S))^2$ sumada (@sec:heads-layers). Esta última deja fuera $EE_i [chi_i^2]$, que con $cal(U) = [F]$ no tiene por qué ser pequeño, pues en los planos rápidos $abs(tilde(zeta)^f) approx 0$ y $abs(1 - tilde(zeta)^f) approx 1$. De él, la atención dentro del contexto solo ve la parte centrada $chi_i - EE_i [chi_i]$, pues la constante $EE_i [chi_i]$ se suma a todos los logits observados del contexto.

=== Evaluación de las ediciones <sec:edit-evaluation>

Las reglas de la @sec:plane-selection y de la @sec:heads-layers eligen qué quitar con puntajes calculados en una calibración. Un cabezal KV (@sec:models) se puntúa sumando los puntajes de sus cabezales de query, salvo en la regla que usa $P_h$ (@sec:heads-layers), que toma el mayor $P_h$ de sus cabezales de query no sink, pues la edición quita la rotación de todos ellos; los cabezales sink quedan fuera solo de esa regla.

*Evaluación.* Cada regla se aplica en los 7 modelos con la edición exacta: en los planos de $cal(U)$, la query y las keys pierden su rotación (la matriz $tilde(A)$ de la @prop:removal-cost), en todas las capas y cabezales KV a la vez.
- *Calibración.* Dieciséis ventanas de 1024 tokens de la primera mitad del conjunto de prueba de WikiText-2 @merity2016pointer (artículos de Wikipedia), con 16 queries por ventana (la regla de normas promedia sobre todos los tokens, y EliteKV, sobre todos los pares de query y key); las calibraciones largas usan 16 ventanas de 4096 tokens o 4 de 16000 tokens. Como una lista de $N$ palabras tiene más de $N$ tokens, ninguna calibración tiene la longitud de las tareas con $N = 16384$, y la más cercana es la de 16000 tokens.
- *Pérdida.* El aumento de la log-verosimilitud negativa (NLL) media del siguiente token (nats por token) respecto del modelo intacto, en 16 ventanas de 1024 o de 4096 tokens de la segunda mitad del conjunto de prueba de WikiText-2 o de `code` (código de la biblioteca estándar de Python#footnote[Son ventanas que empiezan al comienzo de una línea elegida al azar del código fuente de 20 módulos de la biblioteca estándar de Python 3.12: `argparse`, `bisect`, `calendar`, `configparser`, `csv`, `dataclasses`, `difflib`, `enum`, `fractions`, `functools`, `heapq`, `inspect`, `json.decoder`, `json.encoder`, `pathlib`, `shutil`, `statistics`, `tarfile`, `textwrap` y `zipfile`.]). Dos reglas se comparan por la diferencia media de sus aumentos, pareada por ventana, con un intervalo de confianza bootstrap al 95% (BCa @efron1987better).
- *Textos largos.* Con un cuarto de los planos rotados, las reglas de la varianza (con las calibraciones de 1024 y de 16000 tokens), el puntaje transportado a 16000 tokens (@sec:transport), la regla del costo, la asignación por capa (@sec:allocation), EliteKV, el criterio KL y la de normas se evalúan además en 8 ventanas de 16384 tokens de cada corpus, la longitud de las tareas más largas.
- *Tareas.* En cada tarea evaluada (@sec:accuracy), el cambio de la log-verosimilitud de la respuesta respecto del modelo intacto, en nats, en los prompts que el modelo intacto responde bien, de entre 32 prompts por tarea con $N = 12$ y 50 con $N in {1024, 4096, 16384}$, con su intervalo bootstrap sobre esos prompts. Se mide con un cuarto de los planos rotados, o con un cuarto de los cabezales KV o de las capas sin rotación. La regla cuadrática, el puntaje transportado a 4096 tokens y las variantes de la asignación de la @sec:allocation se evalúan solo en los textos.

*Medición reportada.* Los resultados de la @sec:plane-selection y de la @sec:heads-layers son aún de una medición anterior a esta metodología: las tareas son las que cada modelo resuelve con una exactitud de al menos 0.9, los cabezales KV formados solo por cabezales sink son los primeros que quita la regla que usa $P_h$, EliteKV no tiene fine-tuning, y faltan los textos de 16384 tokens, la regla del costo, la cuadrática, el puntaje transportado como regla, el costo exacto, las variantes de la asignación y la referencia medida por capa.

Los recuentos sobre las 28 ternas de modelo, corpus y longitud (7 modelos, 2 corpus y 2 longitudes) son descriptivos, pues las ternas comparten modelos y corpus y no son 28 replicaciones independientes, y no constituyen una prueba de significancia global.

== Selección de planos <sec:plane-selection>

Para convertir un modelo preentrenado a MLA hay que elegir en qué planos de cada cabezal conservar la rotación (@sec:motivation). MHA2MLA @ji2025towards, MHA2MLA-VLM @fan2026mha2mlavlm y EliteKV @zhou2025elitekv eligen esos planos con sus puntajes (@tab:rules); TransMLA @meng2025transmla concentra antes la posición en pocas dimensiones, y el RPD de #cite(<shi2026implicit>, form: "prose") puntúa cada plano por el cambio de la atención al quitar su rotación. Sin términos cruzados, conservar los planos de mayor $d(A^f, cal(S))^2$ minimiza el término posicional del costo (@prop:removal-cost, ítem 2), y conservar los de mayor $Gamma_(f f)$ minimiza el costo completo: son las reglas de la varianza y del costo (@sec:unrotated-planes). Las demás reglas estiman partes del mismo costo o lo ignoran (@tab:rules, última columna), así que la teoría predice cuáles deben perder más. Cada regla conserva, en cada cabezal KV, la rotación de un dieciseisavo, un octavo o un cuarto de los planos.

#figure(
  text(size: 8pt, ruled-table(
    ([*regla*], [*puntaje del plano $f$*], [*relación con el costo*]),
    columns: (1fr, 1.3fr, 1fr),
    align: left,
    inset: (x: 3pt, y: 3pt),
    [varianza],
    [$d(A^f, cal(S))^2 = Var_j (p_j^f) + Var_(i,j) (epsilon_(i j)^f)$],
    [el término posicional con $cal(U) = {f}$ (ítem 2)],
    [costo], [$Gamma_(f f) = C({f})$], [el costo con $cal(U) = {f}$, con $chi$ (ítem 3)],
    [varianza, 4096 y 16000],
    [el mismo, en las calibraciones largas],
    [el mismo, en contextos más largos (@cor:context-length)],
    [cota], [$(abs(tilde(w)^f)^2 + sigma_(w,f)^2) sigma_(zeta,f)^2$], [su cota (@prop:behavior-bounds, ítem 1)],
    [EliteKV @zhou2025elitekv],
    [el lugar del plano en el orden voraz de RoPElite: partiendo de un conjunto vacío, se agrega en cada paso el plano que, rotando con los ya agregados, deja los puntajes previos al softmax del grupo más cerca en norma $L^1$ de los de RoPE completo],
    [el costo del conjunto, con términos cruzados y $chi$, en $L^1$],
    [normas (MHA2MLA @ji2025towards)],
    [la norma media de la query sin rotar del plano por la de sus keys sin rotar],
    [aproximadamente la raíz del presupuesto $abs(tilde(w)^f)^2 + sigma_(w,f)^2$, la cota sin el factor $sigma_(zeta,f)^2$ (@sec:context-length)],
    [KL (MHA2MLA-VLM @fan2026mha2mlavlm)],
    [en cada query, la divergencia KL de su atención sobre las posiciones $0$ a $T$ respecto de la atención con el plano anulado en la query y en las keys],
    [el cambio de la atención, que cuenta también la componente simbólica del plano],
    [planos más rápidos (p-RoPE @barbero2025round)], [$theta_f$], [solo la frecuencia],
  )),
  caption: [Las reglas de selección de planos: cada una conserva, en cada cabezal KV, la rotación de los planos de mayor puntaje.],
) <tab:rules>

=== Comparación de reglas <sec:rule-comparison>

*Predicción.* Ninguna de las reglas publicadas estima el término posicional del costo. La de normas puntúa un plano por la raíz de su presupuesto, que es la cota de la @prop:behavior-bounds, ítem 1, sin el factor $sigma_(zeta,f)^2$, y el criterio KL, por el cambio de la atención, que cuenta también la componente simbólica del plano. Por eso, ambas deberían perder más que la regla de la varianza, y la de normas debería conservar planos con $sigma_(zeta,f)^2 < frac(1, 2)$, cuya fase apenas varía con la posición, pues los planos de mayor norma suelen ser lentos (@sec:prior-barbero). La cota acota el mismo término, y EliteKV mide el costo completo, con $chi$ y los términos cruzados, en norma $L^1$, así que ambas deberían ordenar los planos casi como la regla de la varianza y perder lo mismo. La regla del costo cuenta además $chi$, así que debería perder lo mismo o menos que la de la varianza.

*Resultado.* La regla de la varianza pierde menos que la de normas y que el criterio KL en todos los modelos, corpus, longitudes y fracciones (@tab:rule-comparison, @fig:rule-loss), y en `category`$(4096)$ también pierde mucha menos log-verosimilitud que ellas en 6 de los 7 modelos (todos salvo `Qwen2.5-0.5B`), pero en `category`$(16384)$ solo en `Llama-3.2-3B` y `Llama-3.1-8B` (en los otros 5 pierde más que el criterio KL) (@fig:rule-tasks). Conservar los planos más rápidos, que considera la frecuencia pero no el presupuesto, también pierde más en media en las 28 ternas, con toda fracción (@tab:median-loss). La cota y EliteKV ordenan los planos casi como ella y pierden cantidades del mismo orden. La regla de la varianza pierde menos que EliteKV en la mayoría de las ternas de modelo, corpus y longitud (con un cuarto de los planos, en 20 de las 28, y las otras 8 son las de los Qwen a 4096 tokens), y su puntaje se calcula de 36 a 187 veces más rápido que el orden de EliteKV (sin contar los forward passes, comunes a ambos). Se concluye que las 2 predicciones se cumplen: las reglas que estiman el costo pierden cantidades del mismo orden, y las publicadas que no lo estiman pierden mucho más. Lo que separa con claridad a la teoría de EliteKV no es el puntaje de cada plano, sino el reparto de la rotación entre los cabezales (@sec:allocation).

Como se predijo, la regla de normas conserva sobre todo planos con $sigma_(zeta,f)^2 < frac(1, 2)$, y su desventaja baja a 4096 tokens en los 7 modelos con WikiText-2 y en 5 de los 7 con `code`, cuando esos planos ganan espacio para la posición (@fig:slow-planes, @cor:context-length). Entre modelos, en cambio, la desventaja no crece con la fracción de esos planos que conserva (@fig:slow-planes b, c), al revés de lo que sugiere la predicción.

#figure(
  text(size: 8pt, ruled-table(
    ([*fracción*], [*normas*], [*KL*], [*EliteKV*], [*varianza, 4096*], [*varianza, 16000*]),
    columns: 6,
    align: (left,) + (center,) * 5,
    inset: (x: 3pt, y: 3pt),
    [1/16], [28 / 0 / 0], [28 / 0 / 0], [16 / 10 / 2], [17 / 8 / 3], [26 / 0 / 2],
    [1/8], [28 / 0 / 0], [28 / 0 / 0], [25 / 0 / 3], [19 / 1 / 8], [28 / 0 / 0],
    [1/4], [28 / 0 / 0], [28 / 0 / 0], [20 / 0 / 8], [19 / 2 / 7], [27 / 0 / 1],
    table.hline(stroke: 0.5pt),
    [$rho_"S"$], [0.02 a 0.16], [$-0.03$ a 0.17], [0.92 a 0.97], [0.96 a 0.98], [0.86 a 0.94],
  )),
  caption: [La regla de la varianza frente a las demás, por fracción de planos conservados: en cuántas de las 28 ternas de modelo, corpus y longitud pierde menos, lo mismo y más (intervalo bajo 0, con el 0 o sobre 0). En la última fila, el rango sobre los 7 modelos de $rho_"S"$ entre sus puntajes y los de cada regla sobre los planos de un modelo.],
) <tab:rule-comparison>

#figure(
  text(size: 8pt, ruled-table(
    ([*fracción*], [*normas*], [*KL*], [*más rápidos*], [*EliteKV*], [*varianza*], [*varianza, por capa*], [*varianza, global*]),
    columns: 8,
    align: (left,) + (center,) * 7,
    inset: (x: 3pt, y: 3pt),
    [1/16], [5.41], [4.91], [4.71], [4.03], [3.92], [3.05], [2.12],
    [1/8], [5.02], [3.64], [3.44], [2.35], [2.00], [0.86], [0.48],
    [1/4], [2.52], [1.28], [1.05], [0.10], [0.11], [0.08], [0.08],
  )),
  caption: [La mediana, sobre las 28 ternas de modelo, corpus y longitud, del aumento de la pérdida (nats por token) de cada regla, por fracción de planos conservados. Las 2 últimas columnas son las asignaciones de la @sec:allocation. Con un cuarto, la mediana de EliteKV es menor que la de la regla de la varianza, aunque pierde más en 20 de las 28 ternas (@tab:rule-comparison).],
) <tab:median-loss>

#figure(
  image("/experiments/04_planes/figures/models.pdf"),
  caption: [El aumento de la pérdida al conservar la rotación de un cuarto de los planos de cada cabezal KV, en WikiText-2 a 1024 (a) y a 4096 tokens (b), en escala logarítmica: una columna de puntos por modelo, uno por regla; huecos, la regla de la varianza calibrada a 4096 y a 16000 tokens.],
) <fig:rule-loss>

#figure(
  image("/experiments/04_planes/figures/tasks.pdf"),
  caption: [El cambio de la log-verosimilitud de la respuesta, en nats y en media sobre los prompts, al conservar la rotación de un cuarto de los planos según cada regla (filas), por tarea (paneles) y modelo (columnas), en las tareas evaluadas para cada modelo y sobre los prompts que el modelo intacto responde bien (@sec:accuracy); arriba, la exactitud del modelo intacto.],
) <fig:rule-tasks>

#figure(
  image("/experiments/04_planes/figures/sigma_zeta2_planes.pdf"),
  caption: [(a) La fracción de planos con $sigma_(zeta,f)^2 < frac(1, 2)$ a 1024 tokens entre los que conserva cada regla a un cuarto de los planos, un punto por modelo. (b, c) El cociente entre lo que pierden la regla de normas y la regla de la varianza a un cuarto de los planos, en escala logarítmica, en WikiText-2 (b) y en `code` (c), frente a la fracción de los planos que conserva la regla de normas con $sigma_(zeta,f)^2 < frac(1, 2)$ a la misma longitud: una flecha por modelo, de 1024 tokens (punto) a 4096 tokens (punta).],
) <fig:slow-planes>

=== Transporte de la calibración <sec:transport>

*Predicción.* Por el @cor:context-length, la varianza dependiente de la posición de un plano es su presupuesto por su fracción posicional $Phi^f approx frac(1, 2) sigma_(zeta,f)^2$, que depende solo de $theta_f$ y de la longitud (@prop:phase-moments). Al crecer el contexto, los planos lentos ganan espacio para la posición, así que calibrar a más tokens debería cambiar parte de los planos por otros que a 1024 tokens tienen $sigma_(zeta,f)^2 < frac(1, 2)$, y el puntaje a otra longitud debería obtenerse sin otra calibración, cambiando solo $sigma_(zeta,f)^2$. El *puntaje transportado* a $T_2$ tokens toma el presupuesto de cada plano en la calibración de 1024 tokens (el puntaje de la cota dividido por la media de $sigma_(zeta,f)^2$ en sus queries) y lo multiplica por la mitad de la media de $sigma_(zeta,f)^2$ en las queries de una ventana de $T_2$ tokens, que solo depende de $theta_f$ y de $T_2$. Conservar en cada cabezal KV los planos de mayor puntaje transportado es una regla más, que se evalúa a 4096 y a 16000 tokens como las demás.

*Resultado.* Calibrar la regla de la varianza a 4096 o a 16000 tokens cambia parte de los planos por otros con $sigma_(zeta,f)^2 < frac(1, 2)$ a 1024 tokens: pierde más en los textos de 1024 tokens, en los 7 modelos, y recupera buena parte de `category`$(16384)$ en los Qwen más grandes, donde la calibración de 1024 tokens la pierde casi entera (@fig:rule-loss, @fig:rule-tasks). Así, la longitud de calibración debe corresponder a la de los contextos que el modelo ha de atender. A 4096 y a 16000 tokens, el puntaje transportado conserva de 92 a 96% de los planos que elige la calibración larga, frente a 59 a 86% del puntaje sin transportar (@fig:transport). Se concluye que las 2 predicciones se cumplen y que una calibración corta basta para elegir planos a las longitudes medidas.

#figure(
  image("/experiments/04_planes/figures/transport.pdf"),
  caption: [De los planos que elige la calibración larga (a un cuarto de los planos), la fracción que también elige el puntaje de 1024 tokens, sin transportar (hueco) y transportado a esa longitud (lleno), por modelo, a 4096 (a) y a 16000 tokens (b).],
) <fig:transport>

=== Costo predicho <sec:predicted-cost>

*Predicción.* El *costo predicho* de una selección es la suma del puntaje de la varianza (en la calibración de 1024 tokens) sobre los cabezales KV y los planos que quita, es decir, el costo de la @prop:removal-cost sin términos cruzados ni $chi$. Si la proposición da el costo, y no solo un orden de los planos, el costo predicho debería ordenar las selecciones como la pérdida medida. La correlación se calcula sobre las reglas y las fracciones de la @tab:rules, sin las asignaciones de la @sec:allocation. En las tareas con $N in {4096, 16384}$, el costo se calcula también con la calibración larga más cercana (4096 o 16000 tokens) y con el puntaje transportado a $N$ tokens (@sec:transport). El *costo exacto* de una selección, $sum_(f, g in cal(U)) Gamma_(f g)$ sumado sobre los cabezales KV (@prop:removal-cost, ítem 3), incluye los términos cruzados y $chi$, así que comparar sus correlaciones con las del costo predicho separa el error de la aproximación del de la relación entre el costo y la pérdida.

*Resultado.* Sobre las reglas y las 3 fracciones, el costo predicho ordena las selecciones como la pérdida en la longitud de la calibración, en los 7 modelos y ambos corpus ($rho_"S"$ de 0.90 a 0.97, @fig:cost-loss). La fracción de planos por sí sola no lo explica: dentro de cada fracción, sobre las reglas y las 2 asignaciones de la @sec:allocation, $rho_"S"$ está entre 0.84 y 0.99 en WikiText-2 a 1024 tokens. A 4096 tokens la correlación baja en los Qwen (está entre 0.85 y 0.97 en los 7 modelos), y calibrar a esa longitud no la recupera de forma consistente. En las tareas, a un cuarto de los planos, el costo predicho ordena también el cambio de la log-verosimilitud de la respuesta en los 7 modelos, incluso en `category`$(16384)$ si se calcula con el puntaje transportado a esa longitud, lo que por la @sec:transport no exige otra calibración.

*Modelos con menos planos.* El costo permite comparar también entre modelos. `Qwen2.5-0.5B` y `Llama-3.2-1B` tienen 32 planos por cabezal y los demás, 64, así que con un cuarto de los planos conservan menos planos rotados, y la regla de la varianza les quita el doble de la varianza dependiente de la posición que a los demás modelos de su familia. Dentro de cada familia, son también los modelos en los que la edición daña más `category`$(4096)$ (@fig:rule-tasks), así que ese daño mayor es coherente con la teoría.

#figure(
  image("/experiments/04_planes/figures/cost_loss.pdf"),
  caption: [El aumento de la pérdida frente al costo predicho de cada regla y fracción en WikiText-2 a 1024 tokens, la longitud de la calibración, un panel por modelo, ambos ejes logarítmicos: color, la regla (huecos, las calibraciones largas); forma, la fracción de planos que conservan la rotación; arriba a la izquierda, la correlación de Spearman $rho_"S"$ entre ambos sobre los puntos del panel.],
) <fig:cost-loss>

=== Asignación por costo <sec:allocation>

*Predicción.* Como el costo predicho se suma sobre los cabezales KV, repartir el mismo número de planos rotados según el puntaje de la varianza, en vez de dar la misma fracción a cada cabezal KV, lo reduce por construcción, y debería reducir también la pérdida. Se reparte de 2 modos: en todo el modelo (*asignación global*), con cualquier número de planos rotados en cada cabezal KV, o por capa (*asignación por capa*), con el mismo número de planos rotados, al menos uno, en todos los cabezales KV de una capa. La asignación por capa se elige de forma voraz: en cada paso, la capa cuyo siguiente plano suma más puntaje sobre sus cabezales KV recibe un plano rotado más en cada uno de ellos, y como esa ganancia decrece con cada plano, el reparto voraz es el de menor costo. Es la asignación que una cache de MLA admite directamente, pues cada capa tiene la suya. Para separar el puntaje de la asignación, ambos se varían por separado: la asignación por capa con los puntajes del costo, de normas y KL (las cuotas de cada capa se recalculan con cada puntaje), la asignación global con el del costo, y las cuotas por capa de la regla de la varianza, llenadas en cada cabezal KV con los planos de mayor puntaje de la regla del costo, de normas, KL, de EliteKV o con los más rápidos.

*Resultado.* Con los mismos planos, la asignación global reduce el costo predicho de la regla a entre 0.40 y 0.77 veces su valor, y la asignación por capa, a entre 0.49 y 0.95 veces (@fig:allocation). Con la edición exacta, ambas pierden menos que la regla y que EliteKV, la regla publicada más fuerte, en todas las ternas de modelo, corpus y longitud con un dieciseisavo y un octavo de los planos, y en la mayoría con un cuarto (de 19 a 24 de las 28 ternas). Con un octavo de los planos, en media geométrica sobre las ternas, la asignación por capa pierde 0.45 veces lo que pierde EliteKV, y la global, 0.27 veces. Aun así, con un dieciseisavo y un octavo toda regla daña al modelo (@tab:median-loss), de modo que la asignación es un mejor punto de partida para una conversión y no un modelo terminado. Se concluye que la predicción se cumple, sobre todo con pocos planos: repartir la rotación según el costo conserva mejor el modelo que las reglas publicadas, también con el mismo número de planos en los cabezales de una capa.

#figure(
  image("/experiments/04_planes/figures/allocation.pdf"),
  caption: [El costo predicho de conservar el mismo número de planos rotados con la asignación por capa (a) y la global (b), sobre el de la regla con la misma fracción en cada cabezal KV, en función de la fracción, una línea por modelo; discontinua, el cociente 1.],
) <fig:allocation>

=== Selección con fine-tuning <sec:finetune>

*Predicción.* La @prop:removal-cost mide cuánto se aleja el modelo editado del preentrenado, el punto de partida del fine-tuning que sigue a una conversión; si ese punto de partida importa, las reglas que parten más lejos deberían seguir detrás después del entrenamiento. En `Qwen2.5-0.5B` y `Qwen2.5-1.5B` se entrena el modelo entero bajo partial RoPE, con un cuarto de los planos de cada cabezal KV fijado por una regla (en `Qwen2.5-0.5B`, la de la varianza, la de normas, el criterio KL, EliteKV y los planos más rápidos; en `Qwen2.5-1.5B`, la de la varianza, sus calibraciones largas y la de normas), y el modelo intacto, con RoPE completo, sobre los mismos tokens. Solo se evalúa partial RoPE: la compresión de bajo rango que completa la conversión a MLA queda fuera.
- *Edición diferenciable.* En los planos sin rotación, la query y la key ya rotadas reciben la rotación inversa de su posición, con la atención de PyTorch @paszke2019pytorch; antes de entrenar da la NLL de la edición exacta a menos de $10^(-4)$ nats por token.
- *Entrenamiento.* AdamW @loshchilov2019decoupled sobre todos los parámetros, tasa máxima $5 dot 10^(-5)$ con calentamiento lineal durante el 2% de los pasos y decaimiento coseno hasta un décimo de ella, coeficientes de los momentos 0.9 y 0.95, weight decay de 0.1 solo en las matrices, recorte de la norma del gradiente en 1 y autocast a bfloat16, con lotes de 32 secuencias de 2048 tokens de los primeros 50 millones de tokens de FineWeb-Edu sample-10BT @penedo2024fineweb (los documentos se concatenan en su orden, cada uno seguido del token de fin de texto), en el mismo orden para todas las corridas.
- *Evaluación.* La *brecha* de una corrida es su pérdida menos la del modelo intacto con fine-tuning sobre los mismos tokens, tras 0, 4.98, 12.5, 25.0 y 49.9 millones de tokens; se compara con la de la regla de la varianza como en la evaluación sin entrenamiento (@sec:edit-evaluation).

*Resultado.* Las brechas se achican, sobre todo en los primeros 5 millones de tokens (salvo en `code` en `Qwen2.5-1.5B`), pero las de la regla de normas, el criterio KL y los planos más rápidos quedan por encima de la de la varianza en toda evaluación, corpus y longitud, con todo intervalo sobre 0, y las calibraciones largas quedan cerca de ella (@fig:finetune). En `Qwen2.5-0.5B`, en WikiText-2 a 1024 tokens, la brecha final es de 0.017 nats con la regla de la varianza y de 0.036 con los planos más rápidos, la siguiente regla. Se concluye, con 2 modelos pequeños y una corrida por regla, que la predicción se cumple: la elección de los planos importa también tras el fine-tuning, y las reglas que parten más lejos del modelo no lo alcanzan.

#figure(
  image("/experiments/05_finetune/figures/finetune.pdf"),
  caption: [Partial RoPE con fine-tuning en `Qwen2.5-0.5B` (arriba) y `Qwen2.5-1.5B` (abajo), en función de los tokens de fine-tuning: la brecha de cada corrida, en una escala logarítmica común a todos los paneles, en WikiText-2 a 1024 (a) y a 4096 tokens (b) y en `code` a 1024 tokens (c).],
) <fig:finetune>

== Supresión en cabezales y capas <sec:heads-layers>

Por la @sec:unrotated-planes, las reglas de la varianza y del costo quitan la rotación de los cabezales KV, o de las capas, de menor $d(A, cal(S))^2$ o de menor $C([F])$, sumados sobre sus cabezales de query, en la calibración de 1024 tokens. Se comparan con:
- *Cabezales* (un cuarto o la mitad de los cabezales KV): el menor valor del mayor $P_h$ de sus cabezales de query no sink (los cabezales KV formados solo por cabezales sink, al final), la mayor varianza y 3 sorteos al azar.
- *Capas* (un cuarto de las capas): una de cada 4 (el patrón de los modelos híbridos), las primeras, las últimas y 3 sorteos.
Además, se quita la rotación de cada capa sola y, como referencia, la de las capas que menos pierden solas en WikiText-2 a 1024 tokens, tantas como quitan las reglas. Esta referencia se mide en las mismas ventanas de la evaluación, así que no es una regla de la calibración, sino lo que se logra al elegir capas por lo que pierde cada una sola, medido directamente.

*Predicción.* Por la @prop:removal-cost, ítem 1, con $cal(U) = [F]$, quitar la rotación de un cabezal cuesta exactamente su $d(A, cal(S))^2$ más $EE_i [chi_i^2]$, así que las reglas de la varianza y del costo deberían perder menos que el azar, que la elección opuesta y que los patrones fijos, y la del costo, lo mismo o menos que la de la varianza; elegir por $P_h$, que normaliza el costo y pierde su escala, debería perder más; lo que pierde una capa sola debería seguir a su costo; y el costo exacto de lo que quita cada plan debería ordenar los planes como la pérdida.

*Resultado.* La regla de la varianza para cabezales pierde menos que los sorteos y que la mayor varianza en todos los modelos, corpus, longitudes y fracciones, con todo intervalo bajo 0 salvo 2 (@fig:heads-layers a, b), y a un cuarto pierde poca log-verosimilitud en las tareas, salvo en `category` en los 2 modelos más pequeños. Elegir por $P_h$ pierde mucho más en los Llama, pero no en los Qwen, y la diferencia coincide con los cabezales KV formados solo por cabezales sink, que esa regla quita primero y que solo existen en los Llama, así que esta predicción no se confirma. En capas, la regla de la varianza pierde menos que el patrón híbrido (en las 28 ternas, donde este pierde 3.5 veces lo que ella en media geométrica), las primeras capas (en las 28) y los sorteos (en 82 de las 84 comparaciones, y lo mismo en las otras 2) (@fig:heads-layers c), aunque esto edita un modelo preentrenado con RoPE en todas sus capas, lo que no equivale a un modelo híbrido entrenado con ese patrón, y lo que pierde una capa sola sigue a su varianza, con $rho_"S"$ sobre las capas de 0.72 a 0.91 en WikiText-2 y de 0.35 a 0.92 en `code`. La excepción son las últimas capas, que pierden menos que ella en `Llama-3.2-1B` y, en `code`, en `Qwen2.5-0.5B` (6 de las 28 ternas, todas en los 2 modelos más pequeños), lo mismo en 1 y más en las otras 21.

#figure(
  image("/experiments/04_planes/figures/nope.pdf"),
  caption: [El aumento de la pérdida en WikiText-2 a 1024 tokens al quitar la rotación de un cuarto (a) o de la mitad (b) de los cabezales KV, o de un cuarto de las capas (c), elegidos por cada regla; una columna por modelo, y el rango de 3 sorteos para la elección al azar.],
) <fig:heads-layers>

Por último, con la varianza sumada de los cabezales KV o de las capas que quita como costo predicho de cada plan (sin $EE_i [chi_i^2]$), el costo ordena los planes de cabezales como la pérdida en los 7 modelos ($rho_"S"$ de 0.80 a 0.98), y los de capas solo en 5: en `Qwen2.5-3B` y `Qwen2.5-7B`, la pérdida de quitar varias capas no sigue la suma de sus varianzas, y la predicción falla.

= Conclusiones <sec:conclusions>

Las 4 formas de medir el uso de la posición y del símbolo de la @sec:prior-work son lecturas de una misma descomposición (@tab:prior-measures). Los cabezales entrenados son casi aditivos, por lo que las medidas de un cabezal completo coinciden, y solo la interacción puede hacerlas diferir. Las de un plano, en cambio, ven cada una un factor de un producto: lo que el modelo aprendió (el presupuesto) por lo que la rotación fija (la fracción posicional).

#figure(
  text(size: 8pt, ruled-table(
    ([*trabajo*], [*qué mide*], [*en la matriz contrafactual*], [*qué agrega la descomposición*]),
    columns: (0.8fr, 1fr, 1.2fr, 1.2fr),
    align: left,
    inset: (x: 3pt, y: 3pt),
    [#cite(<urrutia2026decoupling>, form: "prose")],
    [las desviaciones $D_"pos"$ y $D_"sym"$ de los logits al cambiar los símbolos de lugar],
    [$2 d(A, cal(P))^2$ y $2 d(A, cal(S))^2$ en los cabezales aditivos, donde su medida normalizada es $P_h$ (@prop:deviations-components)],
    [la interacción, única fuente de diferencias, y un principio de exclusión más fino (@prop:strong-exclusion)],
    [#cite(<han2025computation>, form: "prose")],
    [el ajuste de los logits por la suma de un término de distancia y otro de contenido],
    [la proyección sobre $cal(P) + cal(S)$, con correlación $sqrt(1 - (b_h)_3)$ (@cor:additive-fit-correlation)],
    [el residuo es la interacción, de modo que una correlación alta indica cabezales casi aditivos],
    [#cite(<barbero2025round>, form: "prose")],
    [las normas medias de la query y de las keys en cada plano],
    [aproximadamente la raíz del presupuesto del plano (@sec:context-length)],
    [la fracción del presupuesto que puede depender de la posición, menor que un 10% en los planos lentos],
    [#cite(<chen2024what>, form: "prose")],
    [el ángulo entre las filas de los pesos de cada plano],
    [si son colineales, todos los símbolos comparten un perfil posicional, salvo escala y signo (@cor:collinear-factors)],
    [la colinealidad no basta para que el plano sea posicional],
  )),
  caption: [Los trabajos previos de la @sec:prior-work, leídos en la matriz contrafactual.],
) <tab:prior-measures>

Por otro lado, la varianza que hace posicional a un cabezal es también una parte exacta del costo, en los logits, de quitarle la rotación, y en la mayoría de las pruebas ordena el daño al modelo. Así, una calibración corta indica, antes de entrenar, dónde un modelo preentrenado puede perder la rotación.

*Limitaciones.*
- La matriz contrafactual fija los vectores $x_t$, que ya llevan posición, de modo que aísla lo que agrega la codificación posicional y no el efecto de volver a ejecutar el modelo con un token en otro lugar (@sec:matrix).
- En la medición reportada, ningún modelo resuelve una tarea posicional ni una de interacción, de modo que la prueba causal no cubre ninguna de ellas (@sec:causal).
- Los recuentos sobre las 28 ternas, que comparten modelos y corpus, son descriptivos (@sec:edit-evaluation).
- La relación entre el costo y la pérdida es empírica, y se debilita a 4096 tokens y al quitar la rotación de varias capas (@sec:predicted-cost, @sec:heads-layers).
- Quitar la rotación no reduce por sí solo la KV cache, y el fine-tuning cubre 2 modelos pequeños, sin compresión de bajo rango (@sec:motivation, @sec:finetune).

#place.flush()
#pagebreak(weak: true)
#bibliography("/docs/references.bib", style: "apa")
