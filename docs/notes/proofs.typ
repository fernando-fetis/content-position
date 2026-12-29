#import "/docs/notes/style.typ": *
#let lemma = statement.with("Lema", result-color)
#show: note.with(title: [Demostraciones])
#show figure.where(kind: "thm"): it => block(breakable: false, it)

= Tareas y logits

== Tipos de tarea

Se escribe $[N] := {1, ..., N}$ e $ind_E$ para el indicador de una condición $E$. Fijada la pregunta, se numera la lista desde 1. Se supone que, dada la pregunta, el largo $T$ y el token final $X_T$ son conjuntamente independientes de la lista y su respuesta, y que la pregunta y $T$ determinan las posiciones de la lista. Así, se puede fijar un par posible $(T,X_T)$ para comparar todas las listas. Numerar sus posiciones en orden da un logit sobre $[N]$. Recíprocamente, un logit sobre $[N]$ se aplica en cada prompt usando el índice de cada posición en la lista. Ambas operaciones conservan la dependencia posicional, simbólica o aditiva.

Un logit asigna a cada palabra $e$ en la posición $j$ el valor $L(e,j)$, con la query fija. Resuelve la tarea si la respuesta es el máximo estricto en toda lista posible. Si basta la posición o basta la palabra, la tarea es posicional o simbólica, respectivamente, y redundante si bastan ambas por separado. Si ninguna basta, se distingue si basta una suma $L_"p" (j) + L_"s" (e)$ (aditiva), si solo basta una función más general (de interacción) o si ninguna función resuelve la tarea (compuesta). Estas alternativas son exhaustivas y excluyentes, pues cada forma de logit está contenida en la siguiente al pasar de una sola variable a una suma y luego a una función arbitraria.

#lemma[punto fijo único][En $[N]$ existe una permutación con un único punto fijo si y solo si $N != 2$. Para $N >= 3$, ninguna suma de una función de la posición y otra de la palabra identifica el punto fijo en todas estas permutaciones.] <lem:proof-fixed>

*Demostración.* Para $N = 1$ basta la identidad. Con 2 elementos, fijar uno obliga a fijar ambos. Para $N >= 3$, se fija $r in [N]$ y se recorren los demás elementos en un solo ciclo, en orden creciente con retorno al principio.

En esta permutación, la posición $r+1$ contiene la palabra $v_(r+2)$, donde los índices se leen módulo $N$ en $[N]$ y $v_j$ designa la palabra del número $j$. Si una suma resolviera la tarea, para cada $r$ se tendría
$
  L_"p" (r) + L_"s" (v_r) > L_"p" (r+1) + L_"s" (v_(r+2)).
$
Al sumar sobre $r$, cada posición y cada palabra aparecen una vez en cada lado, lo que contradice la desigualdad estricta.

Dos tareas son isomorfas si al renombrar las palabras y las preguntas mediante biyecciones se obtiene la misma ley de la lista, la pregunta y el índice de la respuesta.

#proposition[tipos de las tareas][
  + Dos tareas isomorfas son del mismo tipo.
  + Para todo $N >= 4$ en que cada tarea está definida, `index` es posicional, `category` es simbólica, `last category` es aditiva, `fixed point` es de interacción y `successor` es compuesta.
] <prop:proof-task-types>

*Demostración.* El cambio de nombres conserva las listas posibles y sus respuestas. Para cada pregunta renombrada se evalúa el logit original sobre la palabra recuperada por la biyección inversa, en la misma posición. Se conservan todos los valores y la forma del logit, incluida la separación en una suma. El cambio inverso da la otra implicación.

Se supone que el vocabulario contiene al menos cuatro palabras y que cada categoría tiene al menos dos palabras y deja al menos una fuera. Para la clasificación se usan las siguientes listas, todas de probabilidad positiva. La respuesta aparece una sola vez. Cuando sobran posiciones se rellenan con una palabra distinta de las indicadas y ajena a la categoría pedida si la hay.

+ *`index`.* Si se pide la posición $n$, basta $ind_(j=n)$. Al intercambiar dos palabras distintas, una en $n$ y otra fuera de $n$, cada una debe superar a la otra en una de las listas. Un logit simbólico no puede hacerlo.
+ *`category`.* Si $cal(W)_c$ es la categoría pedida, basta $ind_(e in cal(W)_c)$. Su única palabra puede ocupar cualquier posición, mientras que un logit posicional tiene el mismo máximo en todas las listas.
+ *`last category`.* Con dos palabras distintas de la categoría basta $N ind_(e in cal(W)_c) + j$. Ambas superan al resto y gana la última. Intercambiarlas invierte la preferencia simbólica requerida. Colocarlas en las posiciones 1 y 2 o en 1 y 3 cambia la respuesta de posición.
+ *`fixed point`.* Basta $ind_(e=v_j)$. El @lem:proof-fixed excluye toda suma.
+ *`successor`.* Para la palabra pedida $e$, se eligen otras tres palabras distintas $a,b,c$. Las listas que empiezan por $(e,a,c,b)$ y $(c,a,e,b)$ exigen respectivamente $L(a,2)>L(b,4)$ y $L(b,4)>L(a,2)$. Esto excluye incluso un logit arbitrario.

Por lo tanto, ningún par de estas tareas es isomorfo para los largos considerados.

== Tareas puras

En una tarea idealizada, la query es fija y el contexto $X$ tiene $T-1$ símbolos. Resolverla exige un máximo estricto en la posición $y$ para cada par $(X,y)$ de probabilidad positiva. Para precisar qué componente es necesaria se introduce primero la descomposición.

En adelante, $T >= 2$ y los índices $i,j,t$ son uniformes en $[T-1]$ e independientes cuando aparecen juntos. Con $x_i$ el símbolo de la posición $i$, se define la matriz contrafactual $A_(i j) := L(x_T,T,x_i,j)$ y se escribe
$
  mu &:= EE_(i,j) [A_(i j)], & p_j &:= EE_i [A_(i j)] - mu, \
  s_i &:= EE_j [A_(i j)] - mu, & epsilon_(i j) &:= A_(i j) - mu - p_j - s_i.
$
Un cabezal es aditivo si $epsilon=0$. Es puro en una componente entre $p,s,epsilon$ si las otras dos se anulan.

#proposition[descomposición en varianzas][
  + *Medias nulas.* $EE_j [p_j] = EE_i [s_i] = 0$. Además, $EE_i [epsilon_(i j)] = 0$ para todo $j in [T-1]$ y $EE_j [epsilon_(i j)] = 0$ para todo $i in [T-1]$.
  + *Ortogonalidad.* Como variables aleatorias de $(i, j)$, $p_j$, $s_i$ y $epsilon_(i j)$ no están correlacionadas dos a dos. En particular,
    $
      Var_(i,j) (A_(i j)) = Var_j (p_j) + Var_i (s_i) + Var_(i,j) (epsilon_(i j)).
    $
  + *Casos puros.* El cabezal es posicional puro si y solo si todas las columnas de $A$ son constantes. De manera dual, el cabezal es simbólico puro si y solo si todas sus filas son constantes.
] <prop:proof-variance-decomposition>

*Demostración.* Al promediar las medias de las columnas o las de las filas se obtiene $mu$. Por tanto, $p$ y $s$ tienen media nula. En cada columna,
$
  EE_i [epsilon_(i j)] = (mu+p_j)-mu-p_j-EE_i [s_i]=0.
$
En cada fila se obtiene $(mu+s_i)-mu-EE_j [p_j]-s_i=0$.

Por independencia, $EE_(i,j) [p_j s_i]=EE_j [p_j] EE_i [s_i]=0$. Para el producto $p_j epsilon_(i j)$ se promedia primero en $i$, y para $s_i epsilon_(i j)$, en $j$. Ambos promedios interiores se anulan. Al desarrollar el cuadrado de $A_(i j)-mu$ quedan solo los tres cuadrados.

Si $s=epsilon=0$, cada columna vale $mu+p_j$. Recíprocamente, si las columnas son constantes, todas las filas son iguales y tienen media $mu$, de modo que $s=0$. Cada entrada coincide con su media de columna y queda $epsilon=0$. La transposición intercambia filas y columnas y permuta $p$ y $s$, lo que prueba el otro caso.

#definition[tarea pura][Una tarea idealizada es una distribución sobre pares $(X,y)$ de un contexto y su respuesta. Es pura en una componente si algún cabezal puro en ella la resuelve en todos sus contextos y todo cabezal que la resuelve tiene esa componente no nula en cada contexto.] <def:proof-pure-task>

#proposition[ejemplos de tareas puras][Sean $T >= 4$ y $cal(V)$ un vocabulario finito.
  + *`shift`.* Dado $u_0 in [T-1]$, sea $D$ la tarea cuyos contextos tienen símbolos $X_t tilde unif(cal(V))$ independientes y cuya respuesta es $y = T - u_0$ (la posición que está $u_0$ lugares antes de la query). Entonces, $D$ es una tarea posicional pura.
  + *`search`.* Dado un conjunto no vacío de símbolos buscados, $cal(B) subset.neq cal(V)$, sea $D$ la tarea cuya respuesta es $y tilde unif([T-1])$ y cuyos contextos tienen, de forma independiente, $X_y tilde unif(cal(B))$ y $X_t tilde unif(cal(V) without cal(B))$ para $t != y$, de modo que el único símbolo buscado está en la respuesta. Entonces, $D$ es una tarea simbólica pura.
  + *`fixed point`.* Para $cal(V) = {v_1, ..., v_(T-1)}$, sea $D$ la tarea cuyo contexto es $X_t = v_(pi(t))$, $t in [T-1]$, con $pi$ uniforme sobre las permutaciones de $[T-1]$ con exactamente un punto fijo, y cuya respuesta es ese punto fijo (la única posición $y$ con $pi(y) = y$). Entonces, $D$ es una tarea de interacción pura. En particular, ningún cabezal aditivo la resuelve.
] <prop:proof-pure-tasks>

*Demostración.* Se escribe $L(v,j)$ para el logit del símbolo $v$ en $j$. Es el mismo en todos los contextos. Esta condición permite obtener desigualdades entre entradas contrafactuales usando contextos distintos.

*`shift`.* Basta $ind_(j=y)$, cuyas columnas son constantes. Para cualquier solución y cada símbolo $v$, el contexto constante de valor $v$ exige $L(v,y)>L(v,j)$ para todo $j != y$. Al promediar estas desigualdades sobre los símbolos de cualquier contexto se obtiene $p_y>p_j$.

*`search`.* Basta $ind_(v in cal(B))$, cuyas filas son constantes. Para $a in cal(B)$, $b in cal(V) without cal(B)$ y $j != t$, existe un contexto con $a$ en $j$ y $b$ en $t$. Luego $L(a,j)>L(b,t)$. Al promediar sobre todos los pares distintos, cada índice aparece el mismo número de veces en ambos lados. Así, $EE_j [L(a,j)]>EE_j [L(b,j)]$. En todo contexto resulta $s_y>s_t$ para $t != y$.

*`fixed point`.* Para $L(v_r,j):=ind_(r=j)$ hay un 1 por fila y por columna. Todas sus medias son $1/(T-1)$ y la diagonal tiene un único 1. Así, $p=s=0$ y el máximo es el requerido. Si una solución tuviera $epsilon=0$ en algún contexto, como allí aparece todo el vocabulario, la fila de cada $v_r$ daría $L(v_r,j)=mu+s_(pi^(-1) (r))+p_j$ para todo $j$. Esta suma resolvería todos los contextos, en contradicción con el @lem:proof-fixed.

= Componentes de la matriz contrafactual

== Codificaciones y atención

#proposition[codificaciones aditivas][Si existen funciones $L_"p" : [T-1] -> RR$ y $L_"s" : RR^(d_"model") -> RR$ tales que $L(x_T, T, x, j) = L_"p" (j) + L_"s" (x)$ para todo símbolo $x in RR^(d_"model")$ y toda posición $j in [T-1]$, entonces el cabezal es aditivo. En este caso, para todo $i, j in [T-1]$:
  $
    mu = EE_t [L_"p" (t)] + EE_t [L_"s" (x_t)], quad p_j = L_"p" (j) - EE_t [L_"p" (t)], quad s_i = L_"s" (x_i) - EE_t [L_"s" (x_t)], quad epsilon_(i j) = 0.
  $] <prop:proof-additive-encodings>

*Demostración.* La media de la columna $j$ es $L_"p" (j)+EE_t [L_"s" (x_t)]$ y la de la fila $i$ es $EE_t [L_"p" (t)]+L_"s" (x_i)$. Al promediar la primera en $j$ se obtiene $mu$. Restarla de ambas medias da $p_j$ y $s_i$. Al sumar las tres cantidades se recupera $A_(i j)$, por lo que el residuo es nulo.

Con $q:=q(x_T)$ la query y $k(x_i)$ la key en $RR^(d_h)$, NoPE usa el producto interno dividido por $sqrt(d_h)$. ALiBi le suma $-m_h(T-j)$, con pendiente $m_h>0$. T5 usa el producto sin dividir y suma el sesgo $r_(I(T-j))$, donde $I$ asigna cada distancia a una coordenada del vector $r$.

#corollary[componentes de NoPE, ALiBi y T5][Sea $tilde(k) := EE_t [k(x_t)] in RR^(d_h)$ la media de las keys del contexto. Los cabezales con NoPE, ALiBi y T5 son aditivos y, para todo $i, j in [T-1]$, sus componentes posicional y simbólica son:
  $
    "NoPE:" quad & p_j = 0, quad && s_i = frac(1, sqrt(d_h)) inner(q, k(x_i) - tilde(k)), \
    "ALiBi:" quad & p_j = m_h (j - frac(T, 2)), quad && s_i = frac(1, sqrt(d_h)) inner(q, k(x_i) - tilde(k)), \
    "T5:" quad & p_j = r_(I(T - j)) - EE_t [r_(I(t))], quad && s_i = inner(q, k(x_i) - tilde(k)).
  $] <cor:proof-additive-components>

*Demostración.* Por la @prop:proof-additive-encodings basta centrar cada sumando. Por linealidad, al centrar el producto interno se reemplaza $k(x_i)$ por $k(x_i)-tilde(k)$. El término posicional de NoPE es cero. En ALiBi, $EE_j [j]=T/2$ al emparejar $j$ con $T-j$. En T5, $T-j$ recorre las mismas distancias que $j$, así que el sesgo medio es $EE_t [r_(I(t))]$.

#corollary[reparto de la atención][Para $lambda_t=A_(t t)$ en el contexto y $alpha=softmax(lambda_0,...,lambda_T)$, se cumple
$
  alpha_t = frac(e^mu,sum_(n=0)^T e^(lambda_n)) e^(p_t) e^(s_t) e^(epsilon_(t t)), quad t in [T-1].
$
En un cabezal aditivo la atención dentro del contexto es proporcional a $softmax(p)_t softmax(s)_t$.] <cor:proof-attention>

*Demostración.* Se sustituye la descomposición en $e^(lambda_t)$ y se separa la exponencial de la suma en un producto. Al dividir por la masa total del contexto se cancela el factor común, que contiene ambos logits externos. Si $epsilon=0$, normalizar por separado $e^(p_t)$ y $e^(s_t)$ solo introduce dos factores constantes.

#pagebreak(weak: true)

== Interacción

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
] <prop:proof-interaction-readings>

*Demostración.* Las medias de la fila $i$ y la columna $j$ son $mu+s_i$ y $mu+p_j$. Al restarlas quedan $p_j+epsilon_(i j)$ y $s_i+epsilon_(i j)$, respectivamente. Por la @prop:proof-variance-decomposition, sus medias sobre $i$ y sobre $j$ son $p_j$ y $s_i$. De ahí que ambas varianzas promediadas sean $EE_(i,j) [epsilon_(i j)^2]$. Los perfiles coinciden exactamente cuando sus diferencias respecto de la media se anulan, es decir, cuando $epsilon=0$.

En cada diferencia entre columnas se cancelan $mu$ y $s_i$. La diferencia $p_(j_2)-p_(j_1)$ es común a ambas filas y también se cancela. Los cuatro términos restantes tienen la misma varianza. Dos términos sin índice compartido son independientes. Si comparten fila, al fijar esa fila las columnas son independientes y cada término tiene media cero. El producto tiene entonces media cero. Lo mismo ocurre al compartir columna. Así, las cuatro varianzas se suman.

#proposition[interacción pequeña en varianza][Para todo $T in NN$ lo suficientemente grande existe una matriz $A in cal(M)_(T-1)(RR)$, dependiente de $T$, cuyas componentes cumplen $norm(p)_infinity, norm(s)_infinity <= 1$ y
  $
    frac(Var_(i,j) (epsilon_(i j)), Var_(i,j) (A_(i j))) -> 0 quad "cuando" T -> infinity,
  $
  con la siguiente propiedad:

  Si $lambda_t = A_(t t)$, $t in [T-1]$, son los logits de la query en el contexto y $lambda_0, lambda_T in RR$ los logits de las posiciones 0 y $T$, ambos acotados por una constante independiente de $T$, entonces, para $alpha := softmax(lambda_0, ..., lambda_T)$:
  - $alpha_1 -> 1$ cuando $T -> infinity$.
  - Si cada $lambda_t$ se reemplaza por $lambda_t - epsilon_(t t)$ (sin cambiar $lambda_0$ ni $lambda_T$), entonces $norm(alpha)_infinity -> 0$ cuando $T -> infinity$.
] <prop:proof-small-interaction>

*Demostración.* Sea $N:=T-1>=2$. Se elige $p_j:=(2j-N-1)/N$, de media cero y módulo menor que 1. Para concentrar la interacción en una entrada sin cambiar las medias, se toma $a_1:=1$ y $a_i:=-1/(N-1)$ para $i>1$. Se define
$
  A_(i j):=p_j+3 ln(N) a_i a_j.
$
Como $EE_i [a_i]=0$, el segundo sumando tiene medias de fila y columna nulas. Por tanto es $epsilon_(i j)$ y $mu=s_i=0$. Además $EE_i [a_i^2]=1/(N-1)$, así que
$
  Var_(i,j) (epsilon_(i j))=frac(9 ln^2(N),(N-1)^2) -> 0, quad Var_j (p_j)=frac(N^2-1,3N^2) -> frac(1,3).
$
La segunda igualdad se obtiene al desarrollar el cuadrado con $sum_(j=1)^N j=N(N+1)/2$ y $sum_(j=1)^N j^2=N(N+1)(2N+1)/6$, identidades que se verifican restando los valores en $N$ y $N-1$ y comprobando el caso $N=1$. La @prop:proof-variance-decomposition da el límite del cociente.

En la diagonal, $lambda_1>=3 ln(N)-1$ y los otros logits están acotados superiormente por $1+3 ln(N)/(N-1)^2$ dentro del contexto. Si $K>=1$ acota en módulo también los logits externos y los restantes, se tiene $1/alpha_1-1 <= (N+1)e^(K+1)/N^3 -> 0$. Sin interacción, todos los logits pertenecen a $[-K,K]$ y cada peso es a lo más $e^(2K)/(N+2)$.

== Distancias y ratios

Si $A$ no es constante, $b_h$ es la terna de varianzas de $p,s,epsilon$ dividida por $Var_(i,j) (A_(i j))$. Por la @prop:proof-variance-decomposition sus coordenadas son no negativas y suman 1. Para el ratio posicional se cuenta la interacción junto a la posición, y para el simbólico, junto al símbolo. Al normalizar se obtiene
$
  P_h:=frac((b_h)_1+(b_h)_3,1+(b_h)_3), quad S_h:=frac((b_h)_2+(b_h)_3,1+(b_h)_3)=1-P_h.
$
Así, los vértices posicional, simbólico y de interacción dan respectivamente $1,0,1/2$ para $P_h$. El último valor se obtiene siempre que las dos primeras varianzas coincidan.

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
] <prop:proof-distance-to-pure>

*Demostración.* Las matrices constantes, las de columnas constantes centradas globalmente, las de filas constantes centradas globalmente y las de $cal(E)$ son ortogonales dos a dos. En efecto, la media de cada una de las tres últimas es cero y los productos cruzados tienen media cero por el mismo cálculo de la @prop:proof-variance-decomposition, que solo usa las condiciones de centrado. Toda matriz es suma de los cuatro términos. Si una suma así es cero, su norma al cuadrado es la suma de las cuatro normas al cuadrado y cada término se anula. Esto prueba la unicidad y, al exigir $mu=0$, la suma directa indicada.

La condición de media nula determina una entrada a partir de las demás. Por ello $cal(M)_0$ tiene dimensión $(T-1)^2-1=T(T-2)$. En cada uno de los dos primeros sumandos basta elegir un vector centrado de largo $T-1$, con $T-2$ entradas libres. Por diferencia, $cal(E)$ tiene dimensión $T(T-2)-2(T-2)=(T-2)^2$.

Cada espacio $cal(C)$ es suma de la parte constante y una o ambas partes principales. Son subespacios cerrados, pues las componentes que se exige anular son funciones lineales continuas de las entradas. Sea $B_*$ la suma de los términos de $A$ que pertenecen a la descomposición de $cal(C)$. Para todo $B in cal(C)$, el residuo $A-B_*$ es ortogonal a $B_*-B$. Por tanto,
$
  d(A,B)^2=d(A,B_*)^2+d(B_*,B)^2.
$
El mínimo se alcanza únicamente en $B_*$. Los residuos son $s_i+epsilon_(i j)$, $p_j+epsilon_(i j)$ y $epsilon_(i j)$, en el orden del enunciado. Sus normas al cuadrado son las sumas de las varianzas correspondientes.

Al sumar las dos primeras distancias al cuadrado se obtiene $Var_(i,j) (A_(i j))+Var_(i,j) (epsilon_(i j))$, positivo si $A$ no es constante. Dividir cada una por esa suma da los ratios. Uno vale 1 exactamente cuando la otra distancia se anula, y el orden de los ratios es el de sus numeradores.

Por tanto, conservar solo $s$, solo $p$ o ambas junto a $mu$ en los logits observados equivale a tomar la diagonal de la proyección simbólica, posicional o aditiva. El argumento se aplica también a la matriz de distancias y símbolos de @han2025computation, pues permutar o transponer los índices conserva la suma de cuadrados. La matriz ajustada es única aunque sumar una constante a un efecto y restarla al otro deje la suma intacta.

#corollary[correlación del ajuste aditivo][Si $Var_j (p_j) + Var_i (s_i) > 0$, la correlación de Pearson entre $A_(i j)$ y su proyección aditiva $mu + p_j + s_i$, con $(i, j)$ uniforme en $[T-1]^2$, es
  $
    sqrt(1 - (b_h)_3).
  $] <cor:proof-additive-fit-correlation>

*Demostración.* Al centrar el ajuste queda $p_j+s_i$. Su covarianza con $A_(i j)$ es su propia varianza, pues el residuo es ortogonal al ajuste. Al dividir por las dos desviaciones estándar, positivas por hipótesis, queda la raíz del cociente entre la varianza del ajuste y la de $A$. Por la @prop:proof-variance-decomposition ese cociente es $1-(b_h)_3$.

== Desviaciones y varianza total

Siguiendo a @urrutia2026decoupling se definen $d_"pos" (i,j):=A_(i j)-A_(j j)$ y $d_"sym" (i,j):=A_(i j)-A_(i i)$. Sus cuadrados medios sobre $(i,j)$ son $D_"pos"$ y $D_"sym"$, respectivamente. Cada uno se anula exactamente cuando todas las diferencias correspondientes son cero, es decir, cuando las columnas o las filas, respectivamente, son constantes.

#proposition[desviaciones y componentes][
  + *Caso general.* Para todo cabezal y toda entrada,
    $
      D_"pos" = d(A, cal(P))^2 + EE_t [(s_t + epsilon_(t t))^2], quad D_"sym" = d(A, cal(S))^2 + EE_t [(p_t + epsilon_(t t))^2].
    $
  + *Cabezales aditivos.* Si $epsilon = 0$, entonces $D_"pos" = 2 d(A, cal(P))^2$, $D_"sym" = 2 d(A, cal(S))^2$ y, si además $A$ no es constante, el comportamiento normalizado $frac(D_"sym", D_"pos" + D_"sym")$ es igual a $P_h$.
] <prop:proof-deviations-components>

*Demostración.* Para una variable real $Y$ y una constante $a$, al escribir $Y-a=(Y-EE[Y])+(EE[Y]-a)$ el producto cruzado tiene media cero. Así,
$
  EE[(Y-a)^2]=Var(Y)+(EE[Y]-a)^2.
$
En la columna $j$ se toma $Y=A_(i j)$ con $i$ uniforme y $a=A_(j j)$. La diferencia entre la media y $a$ es $-s_j-epsilon_(j j)$. La varianza de columna promediada en $j$ es la distancia cuadrática a $cal(P)$ por la @prop:proof-distance-to-pure. En la fila $i$ se toma $a=A_(i i)$ y se obtiene $-p_i-epsilon_(i i)$ y la distancia cuadrática a $cal(S)$. Si $epsilon=0$, cada segundo término coincide con el primero. El factor 2 se cancela en el cociente.

#proposition[principio de exclusión fuerte][Para todo cabezal y toda entrada,
  $
    frac(1, 2) (sqrt(D_"pos") - sqrt(D_"sym"))^2 <= Var_t (L(x_T, T, x_t, t)) <= frac(1, 2) (sqrt(D_"pos") + sqrt(D_"sym"))^2 <= D_"pos" + D_"sym",
  $
  y la última desigualdad es una igualdad si y solo si $D_"pos" = D_"sym"$.] <prop:proof-strong-exclusion>

*Demostración.* Para $lambda_t:=A_(t t)$ se tiene $lambda_i-lambda_j=d_"pos" (i,j)-d_"sym" (i,j)$. Por independencia,
$
  EE_(i,j) [(lambda_i-lambda_j)^2]=2 EE_t [lambda_t^2]-2 EE_t [lambda_t]^2=2 Var_t (lambda_t).
$
Al desarrollar el cuadrado de la diferencia de desviaciones, el producto medio queda entre $-sqrt(D_"pos" D_"sym")$ y $sqrt(D_"pos" D_"sym")$ por Cauchy y Schwarz. Sustituir los extremos y dividir por 2 da las dos primeras cotas. La diferencia entre los dos últimos miembros es $(sqrt(D_"pos")-sqrt(D_"sym"))^2/2$, nula exactamente en el caso indicado. En particular, si ambas desviaciones se anulan, los logits del contexto son iguales y su atención se reparte uniformemente.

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
] <prop:proof-total-variance>

*Demostración.* Para cada $y in cal(Y)$, se define $m(y):=sum_(z in cal(Z)) g(y,z) PP(Z=z | Y=y)$. Al multiplicar por $PP(Y=y)$ y sumar en $y$, los pesos se vuelven las probabilidades conjuntas, de modo que $EE_Y [m(Y)]=EE_((Y,Z)) [g(Y,Z)]$. Denótese esta media por $a$.

Condicionalmente a $Y=y$, se aplica la identidad de la demostración de la @prop:proof-deviations-components para el cuadrado respecto de $a$. Se obtiene la varianza condicional más $(m(y)-a)^2$. Al promediar en $y$, el miembro izquierdo es la varianza total por la misma suma de probabilidades conjuntas y el segundo término es $Var_Y (m(Y))$. Si hay independencia, $PP(Z=z | Y=y)=PP(Z=z)$, tanto en la media como en la varianza condicional. Esto da el segundo enunciado y permite separar la variación entre cabezales de la variación entre tareas tomando $Y=h$, $Z=D$ y $g(h,D)=P_h (D)$.

#corollary[variación entre cabezales][Sean $h$ y $D$ independientes y uniformes sobre conjuntos finitos no vacíos de cabezales y tareas, con $P_h (D)$ definido en cada par y varianza total positiva. Entonces
$
  eta^2:=frac(Var_h (EE_D [P_h (D)]),Var_(h,D) (P_h (D)))=1-frac(EE_h [Var_D (P_h (D))],Var_(h,D) (P_h (D))) in [0,1].
$
Vale 1 exactamente cuando cada cabezal conserva su ratio entre tareas y 0 exactamente cuando todos tienen el mismo ratio medio.] <cor:proof-variation>

*Demostración.* Se divide la igualdad para variables independientes de la @prop:proof-total-variance por la varianza total. Ambos sumandos son no negativos. Una varianza es nula precisamente si todos los valores posibles coinciden, y la media de las varianzas es nula si y solo si cada una es cero, pues todos los cabezales tienen probabilidad positiva.

= Rotaciones y frecuencias

== Logits de un plano

Se identifica $(a,b)^top in RR^2$ con $a+iu b in CC$, donde $iu^2=-1$. Sean $d_h=2F$, $q^f$ y $k^f$ las coordenadas complejas de la query y la key en el plano $f in [F]$. Las frecuencias satisfacen $0<=theta_f<pi$ salvo indicación expresa.

#lemma[forma compleja de RoPE][Al rotar la query en $T theta_f$ y la key en $j theta_f$, el producto interno en el plano es
$
  Re[q^f overline(k^f) e^(iu (T-j) theta_f)].
$
Su módulo es a lo más $abs(q^f) abs(k^f)$. Si las proyecciones son independientes y centradas, el logit medio es cero a toda distancia.] <lem:proof-rotation>

*Demostración.* Multiplicar por $cos(phi.alt)+iu sin(phi.alt)$ da las coordenadas $(a cos(phi.alt)-b sin(phi.alt),a sin(phi.alt)+b cos(phi.alt))$. Además $Re[u overline(v)]$ suma los productos de las coordenadas correspondientes. Al conjugar la key rotada se invierte el signo de su ángulo y quedan los ángulos restados. La parte real está acotada en módulo por el módulo del producto y la exponencial tiene módulo 1. Por independencia, la esperanza de $q^f overline(k^f)$ es el producto de las medias, nulo. Sumar sobre $f$ y dividir por $sqrt(d_h)$ conserva la media cero, en particular para gaussianas estándar independientes como en @barbero2025round.

#proposition[preferencia de un único plano, @barbero2025round][Con $F=1$, $0<theta_1<pi$ y query y keys no nulas, para todo contexto suficientemente largo y cualquier símbolo señalado existe una permutación en que otro símbolo recibe un logit estrictamente mayor. La atención del señalado es entonces menor que $1/2$.] <prop:proof-one-plane>

*Demostración.* Para cada símbolo el signo es el de $cos(arg q^1-arg k^1+d theta_1)$ a distancia $d$. En cualquier bloque de $ceil(2 pi/theta_1)+1$ distancias consecutivas los ángulos cubren al menos una vuelta con pasos menores que $pi$. Por tanto se visita el interior de cada semicírculo de signo constante, pues saltarlo exigiría un paso de al menos $pi$. Se usan dos bloques disjuntos, uno para ubicar al señalado con signo negativo y otro para ubicar a cualquier competidor con signo positivo. Se completan las demás posiciones arbitrariamente. El denominador del softmax supera el doble de la exponencial del señalado. Sin rotación, en cambio, permutar conserva el logit de cada símbolo.

Para una query fija $q^f:=q^f (x_T)$ se escribe
$
  w_i^f:=q^f overline(k^f (x_i)), quad zeta_j^f:=e^(iu (T-j) theta_f), quad A^f_(i j):=Re[w_i^f zeta_j^f], quad A:=frac(1,sqrt(d_h)) sum_(f=1)^F A^f.
$
Las componentes de $A$ se suman con el mismo factor, pues las medias y las restas son lineales. Para un plano no constante, $b_h^f,P_h^f,S_h^f$ se definen como para el cabezal, usando $A^f$.

== Momentos complejos

Para una variable compleja $z$ de segundo momento finito se escribe $tilde(z):=EE[z]$, $circle(z):=z-tilde(z)$, $sigma^2:=EE[abs(circle(z))^2]$ y $gamma:=EE[circle(z)^2]$. En cada plano se usan $tilde(w)^f,circle(w)_i^f,sigma_(w,f)^2,gamma_w^f$ para $w_i^f$ sobre $i$ y $tilde(zeta)^f,circle(zeta)_j^f,sigma_(zeta,f)^2,gamma_zeta^f$ para $zeta_j^f$ sobre $j$.

#lemma[segundos momentos][Para $a in CC$ y variables complejas $z,u,v$ de segundo momento finito,
$
  EE[abs(z-a)^2]&=sigma^2+abs(tilde(z)-a)^2, quad EE[z^2]=gamma+tilde(z)^2, quad abs(gamma)<=sigma^2, \
  2 Re[u] Re[v]&=Re[u overline(v)+u v], quad 2 (Re[z])^2=abs(z)^2+Re[z^2].
$] <lem:proof-moments>

*Demostración.* En $z-a=circle(z)+(tilde(z)-a)$ los términos cruzados del módulo al cuadrado tienen media cero porque $EE[circle(z)]=0$. Lo mismo ocurre al elevar $z$ al cuadrado. Por la desigualdad triangular $abs(EE[circle(z)^2])<=EE[abs(circle(z)^2)]=sigma^2$. Finalmente $overline(v)+v=2 Re[v]$. Al multiplicar por $u$ y tomar la parte real se obtiene la identidad de productos, y con $u=v=z$, la de cuadrados.

#proposition[pseudovarianza y PCA][Sea $z$ una variable aleatoria compleja de media 0, con varianza $sigma^2 in RR$ y pseudovarianza $gamma in CC$. Entonces, vista como un vector aleatorio de $RR^2$, $z$ tiene sus componentes principales en los ángulos $frac(arg(gamma), 2)$ y $frac(arg(gamma), 2) + frac(pi, 2)$, con varianzas $frac(sigma^2 + abs(gamma), 2)$ y $frac(sigma^2 - abs(gamma), 2)$ respectivamente.

  En particular, si $gamma = 0$, toda dirección es principal (con varianza $frac(sigma^2, 2)$) y, si $sigma^2 > 0$, el cociente $frac(abs(gamma), sigma^2) in [0, 1]$ indica qué tan alargada es la elipse de componentes principales (vale 0 en un círculo y 1 en un segmento).] <prop:proof-pseudovariance-pca>

*Demostración.* La proyección sobre la dirección de ángulo $phi.alt$ es $Re[z e^(-iu phi.alt)]$, de media nula. Por el @lem:proof-moments su varianza es
$
  frac(1,2) (sigma^2+Re[gamma e^(-2 iu phi.alt)]).
$
Si $gamma != 0$, la parte real es $abs(gamma) cos(arg(gamma)-2 phi.alt)$. Su máximo y mínimo se alcanzan en las direcciones indicadas, módulo $pi$. En esos ejes la covarianza es cero, pues para $z e^(-iu arg(gamma)/2)$ la media del cuadrado es real y su parte imaginaria es el doble de la media del producto de las coordenadas. Así, la matriz de covarianza es diagonal en esos ejes. Si $gamma=0$, el mismo cálculo vale en cualquier base ortonormal. La diferencia entre las varianzas extremas es $abs(gamma)$ y su suma es $sigma^2$. Si la suma es positiva, su cociente mide la anisotropía y vale 1 precisamente cuando la varianza menor se anula.

#corollary[presupuesto de un plano][Se tiene $abs(tilde(zeta)^f)^2+sigma_(zeta,f)^2=1$ y
$
  (mu^f)^2+Var_j (p_j^f)+Var_i (s_i^f)+Var_(i,j) (epsilon_(i j)^f) <= EE_i [abs(w_i^f)^2]=abs(tilde(w)^f)^2+sigma_(w,f)^2.
$
El presupuesto $EE_i [abs(w_i^f)^2]$ también acota $(EE_i [abs(w_i^f)])^2$.] <cor:proof-budget>

*Demostración.* Se usa el @lem:proof-moments con $a=0$ para las fases, de módulo 1, y para los factores simbólicos. Por la @prop:proof-variance-decomposition el miembro izquierdo es $EE_(i,j) [(A^f_(i j))^2]$. El @lem:proof-rotation acota cada cuadrado por $abs(w_i^f)^2=abs(q^f)^2 abs(k^f (x_i))^2$. La última cota equivale a $Var_i (abs(w_i^f))>=0$.

== Fases

Para $N>=1$ y $-2 pi<theta<2 pi$ se define $delta_N (0):=1$ y, si $theta != 0$,
$
  delta_N (theta):=frac(sin(N theta/2),N sin(theta/2)), quad v_N (theta):=frac(N theta,2 pi).
$
El número de vueltas $v_N$ también se define en cero por la misma fórmula.

#proposition[propiedades del kernel de Dirichlet][Sea $N >= 2$ un entero.
  + *Paridad.* $delta_N (-theta) = delta_N (theta)$ para todo $theta in (-2 pi, 2 pi)$.
  + *Cotas.* $abs(delta_N (theta)) <= 1$, con igualdad solo en $theta = 0$, y $abs(delta_N (theta)) <= frac(1, N abs(sin(frac(theta, 2))))$ si $theta != 0$.
  + *Ceros.* $delta_N (theta) = 0$ si y solo si $theta = frac(2 pi m, N)$ para algún $m in ZZ$ con $0 < abs(m) < N$.
  + *Vueltas.* Para $0 < abs(theta) < 2 pi$, en términos del número de vueltas $v_N (theta) = frac(N theta, 2 pi)$,
    $
      delta_N (theta) = frac(theta \/ 2, sin(theta \/ 2)) dot frac(sin(pi v_N (theta)), pi v_N (theta)),
    $
    donde el factor $frac(theta \/ 2, sin(theta \/ 2))$ depende solo de $theta$, crece con $abs(theta)$, tiende a 1 cuando $theta -> 0$ y es a lo más 1.05 si $abs(theta) <= 1$. En particular, $delta_N (frac(2 pi v, N)) -> frac(sin(pi v), pi v)$ cuando $N -> infinity$, para todo $v != 0$.
] <prop:proof-dirichlet>

*Demostración.* El cociente es par porque ambos senos son impares. Para $theta != 0$, al multiplicar la suma de exponenciales por $e^(iu theta)-1$ se cancelan los términos interiores. Se obtiene
$
  frac(1,N) sum_(n=1)^N e^(iu n theta)=frac(e^(iu theta) (e^(iu N theta)-1),N(e^(iu theta)-1))=e^(iu (N+1) theta/2) delta_N (theta),
$
donde se usó $e^(iu x)-1=2 iu e^(iu x/2) sin(x/2)$. La identidad también vale en cero. El módulo de la media es a lo más 1. Si vale 1, por el @lem:proof-moments la varianza de estas fases es cero. Las dos primeras coinciden, luego $e^(iu theta)=1$ y $theta=0$ en el dominio. La otra cota resulta de acotar el numerador por 1 en módulo. Fuera de cero, el denominador no se anula, y el numerador se anula exactamente cuando $N theta/2$ es un múltiplo entero de $pi$. El dominio da la restricción sobre $m$.

Para la expresión en vueltas basta sustituir $N theta/2=pi v_N (theta)$. Con $x:=abs(theta)/2 in (0,pi)$, la derivada de $frac(x,sin x)$ tiene el signo de $sin x-x cos x$, que parte de cero y tiene derivada $x sin x>0$. El cociente tiende a 1 en cero porque la derivada del seno allí es 1. Si $x<=1/2$, de $1-cos t=2 sin^2(t/2)<=t^2/2$ e integración entre 0 y $x$ se obtiene $sin x>=x-x^3/6$. Así, $frac(x,sin x)<=24/23<1.05$. Para $theta=2 pi v/N$ el primer factor tiende a 1 y el segundo es constante.

#proposition[momentos de fase][Para $theta in (-2 pi, 2 pi)$, $EE_j [e^(iu (T-j) theta)] = e^(iu T frac(theta, 2)) delta_(T-1) (theta)$. En particular, para todo plano $f in [F]$:
  + *Centro de masa.* $tilde(zeta)^f = e^(iu T frac(theta_f, 2)) delta_(T-1) (theta_f)$.
  + *Desviación.* $circle(zeta)_j^f = e^(iu T frac(theta_f, 2)) (e^(iu (frac(T, 2) - j) theta_f) - delta_(T-1) (theta_f))$.
  + *Varianza.* $sigma_(zeta,f)^2 = 1 - delta_(T-1) (theta_f)^2$.
  + *Pseudovarianza.* $gamma_zeta^f = e^(iu T theta_f) (delta_(T-1) (2 theta_f) - delta_(T-1) (theta_f)^2)$.
] <prop:proof-phase-moments>

*Demostración.* Al recorrer $j$ el contexto, $T-j$ recorre $[T-1]$. La media de exponenciales calculada en la @prop:proof-dirichlet con $N=T-1$ da la primera igualdad, válida también con una sola posición. Para $theta=theta_f$ se obtiene el centro de masa. Al restarlo de $zeta_j^f$ y extraer la fase común queda la desviación indicada. El @cor:proof-budget da la varianza. Para la pseudovarianza, por el @lem:proof-moments,
$
  gamma_zeta^f=EE_j [e^(iu (T-j) 2 theta_f)]-(tilde(zeta)^f)^2.
$
Aplicar la misma media con $2 theta_f in [0,2 pi)$ y sustituir $tilde(zeta)^f$ da el resultado.

#corollary[una vuelta y contextos largos][Si $N:=T-1>=6$ y $2 pi/N<=theta_f<pi$, entonces $abs(tilde(zeta)^f)<=1/3$. Para toda frecuencia fija en $(0,pi)$, al crecer $T$ se tiene
$
  tilde(zeta)^f -> 0, quad sigma_(zeta,f)^2 -> 1, quad gamma_zeta^f -> 0.
$] <cor:proof-phase-limit>

*Demostración.* En el intervalo indicado, $sin(theta_f/2)>=sin(pi/N)$. Por la @prop:proof-dirichlet, $N sin(pi/N)=pi sin(pi/N)/(pi/N)$ crece con $N$ y vale 3 para $N=6$. Esto da la primera cota. Para una frecuencia fija, tanto $delta_N (theta_f)$ como $delta_N (2 theta_f)$ tienden a cero, pues sus denominadores crecen linealmente en módulo. Se concluye por la @prop:proof-phase-moments. La convergencia admite oscilaciones. Por ejemplo, si $theta_f=pi/2$, la varianza de fase vale 1 para $N=4$ y $24/25$ para $N=5$.

== Expresividad

#lemma[serie finita real][Sean $N>=1$ y $a_1,...,a_N in RR$. Para $0<=r<N$ entero, defínanse
$
  c_r:=frac(1,N) sum_(n=1)^N a_n e^(-2 pi iu r n/N), quad h_r:=cases(1 & "si" r=0 " o " 2r=N,2 & "en otro caso").
$
Entonces, para $d in [N]$,
$
  a_d=sum_(r=0)^floor(N/2) h_r Re[c_r e^(2 pi iu r d/N)].
$] <lem:proof-fourier>

*Demostración.* En la suma compleja sobre $0<=r<N$, al sustituir $c_r$, el coeficiente de $a_n$ es $1/N$ por la suma de las $N$ potencias, desde la potencia cero, de $e^(2 pi iu (d-n)/N)$. Si $d=n$ el coeficiente vale 1. En otro caso la razón difiere de 1 y su potencia $N$ vale 1, así que la suma geométrica es cero. Se recupera $a_d$. Como los datos son reales, para $1<=r<N$ el término de índice $N-r$ es el conjugado del de índice $r$. Cada pareja suma el doble de su parte real. El término constante y, para $N$ par, el de índice $N/2$ ya son reales y se cuentan una sola vez.

#proposition[RoPE armónico][Sea $L_0 : RR^(d_"model") times [T-1] -> RR$ una función cualquiera de los símbolos y de las posiciones. Existe un cabezal de RoPE con $F = floor(frac(T - 1, 2)) + 1$ planos, de frecuencias $theta_f := frac(2 pi (f - 1), T - 1) in [0, pi]$#footnote[Cuando $T-1$ es par se admite aquí la frecuencia $pi$.], query fija y keys $k^f : RR^(d_"model") -> CC$ que son funciones cualesquiera del símbolo (no necesariamente de la forma $k(x) = W_K x$) tal que $L_"RoPE" (x_T, T, x, j) = L_0 (x, j)$ para todo $x in RR^(d_"model")$ y $j in [T-1]$.

  En particular, toda tarea pura (@def:proof-pure-task) la resuelve un cabezal de RoPE en su vértice.] <prop:proof-harmonic-rope>

*Demostración.* Con $N:=T-1$ se aplica el @lem:proof-fourier para cada símbolo $x$ a $a_n:=L_0 (x,T-n)$. Los coeficientes $c_r(x)$ dependen solo de ese símbolo. Para $f=r+1$ se eligen $q^f:=1$ y $k^f (x):=sqrt(d_h) h_r overline(c_r(x))$. Por el @lem:proof-rotation, al sumar los planos y dividir por $sqrt(d_h)$ se obtiene la serie en $d=T-j$, de valor $L_0 (x,j)$. Para una tarea pura se toma el logit del cabezal puro que la resuelve, identificando los símbolos finitos con vectores distintos y extendiendo por cero fuera de ellos. Se reproduce cada matriz contrafactual, luego se conservan sus componentes y su máximo observado.

#proposition[aproximación de logits, #cite(<han2025computation>, form: "prose")][Sean $cal(Z) subset RR^(d_"model")$ compacto y $L^star : cal(Z) times {0, ..., T} times cal(Z) -> RR$ una función continua de la query, la distancia y la key. Entonces, para todo $delta > 0$ existen una dimensión $d_h = 2F$, frecuencias $theta_1, ..., theta_F$ y funciones $q, k : cal(Z) -> RR^(d_h)$ tales que, para todo $x, y in cal(Z)$ y $d in {0, ..., T}$,
  $
    abs(frac(1, sqrt(d_h)) sum_(f=1)^F Re[q^f (x) overline(k^f (y)) e^(iu theta_f d)] - L^star (x, d, y)) < delta.
  $] <prop:proof-han-approximation>

*Demostración.* Si $cal(Z)$ es vacío el enunciado es inmediato. En otro caso, para cada $x in cal(Z)$ existe un entorno en el que sustituir la query por $x$ cambia el logit en menos de $delta$ para toda key y distancia. En efecto, de fallar esto se podrían elegir queries que tienden a $x$ con error al menos $delta$. Como las distancias son finitas y las keys pertenecen a un compacto, una subsucesión tendría distancia fija y keys convergentes. Por continuidad ambos logits tenderían al mismo valor.

Por compacidad bastan finitos entornos, con centros $x_1,...,x_M$. A cada query se le asigna el primer entorno que la contiene. Para cada centro y cada key $y$ se construye una lista de largo impar $N:=2T+1$, con $a_n:=L^star (x_m,n-1,y)$ para $1<=n<=T+1$ y ceros en el resto. El @lem:proof-fourier en $d+1$ da
$
  L^star (x_m,d,y)=sum_(r=0)^T Re[h_r c_r(x_m,y) e^(2 pi iu r/N) e^(2 pi iu r d/N)].
$
Se usa un plano por par $(m,r)$, con frecuencia $2 pi r/N<pi$, y $d_h=2M(T+1)$. La query vale 1 en los planos del centro asignado y 0 en los demás. La key es el conjugado de $sqrt(d_h) h_r c_r(x_m,y) e^(2 pi iu r/N)$. Así se obtiene exactamente el logit del centro asignado, con el error requerido en la query original.

= Comportamiento bajo RoPE

== Componentes de un plano

#proposition[formas cerradas por plano][Para todo plano $f in [F]$, las componentes de su matriz contrafactual, $A^f in cal(M)_(T-1)(RR)$, son:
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
] <prop:proof-plane-closed-forms>

*Demostración.* Se desarrolla el producto $(tilde(w)^f+circle(w)_i^f)(tilde(zeta)^f+circle(zeta)_j^f)$ y se toma la parte real. Al promediar en $i$ desaparecen ambos términos con $circle(w)_i^f$ y al promediar en $j$, ambos términos con $circle(zeta)_j^f$. Así se identifican la constante y las componentes principales. El único término que queda es la interacción.

Para variables complejas independientes $u,v$, el @lem:proof-moments aplicado a $u v$ da
$
  2 EE[(Re[u v])^2]=EE[abs(u)^2] EE[abs(v)^2]+Re[EE[u^2] EE[v^2]].
$
En cada componente no constante la media es cero, así que basta calcular este segundo momento. Para $p$ se toman $(u,v)=(tilde(w)^f,circle(zeta)_j^f)$, para $s$, $(circle(w)_i^f,tilde(zeta)^f)$, y para $epsilon$, $(circle(w)_i^f,circle(zeta)_j^f)$. En cada factor centrado el segundo momento del módulo es la varianza y el momento sin conjugar es la pseudovarianza.

Por la @prop:proof-distance-to-pure, los dos primeros residuos son
$
  s_i^f+epsilon_(i j)^f=Re[circle(w)_i^f zeta_j^f], quad p_j^f+epsilon_(i j)^f=Re[w_i^f circle(zeta)_j^f].
$
Aplicar la misma identidad a estos productos, con $abs(zeta_j^f)=1$, da las dos primeras distancias. La tercera es la varianza de la interacción.

#corollary[media sobre los símbolos y ajuste aditivo][Si la key media es nula, el logit medio del plano es cero en cada posición. Si se aproxima el plano por $Re[tilde(w)^f zeta_j^f]+Re[circle(w)_i^f]$, el error en módulo es a lo más $abs(circle(w)_i^f) min(2,(T-j) theta_f)$.] <cor:proof-residual>

*Demostración.* La media sobre $i$ es $Re[tilde(w)^f zeta_j^f]$ y $tilde(w)^f=q^f overline(EE_i [k^f (x_i)])$. Al restar la aproximación de @han2025computation queda $Re[circle(w)_i^f (zeta_j^f-1)]$. Se usa $abs(e^(iu x)-1)=2 abs(sin(x/2))<=min(2,abs(x))$.

#corollary[cotas para las varianzas][Para todo plano $f in [F]$:
  + *Cotas.*
    $
      Var_j (p_j^f) <= abs(tilde(w)^f)^2 sigma_(zeta,f)^2, quad Var_i (s_i^f) <= sigma_(w,f)^2 abs(tilde(zeta)^f)^2, quad Var_(i,j) (epsilon_(i j)^f) <= sigma_(w,f)^2 sigma_(zeta,f)^2.
    $
  + *Holgura de las cotas.* Si las cotas anteriores son positivas, entonces:
    $
      abs(frac(Var_j (p_j^f), abs(tilde(w)^f)^2 sigma_(zeta,f)^2) - frac(1, 2)) <= frac(abs(gamma_zeta^f), 2 sigma_(zeta,f)^2), quad abs(frac(Var_i (s_i^f), sigma_(w,f)^2 abs(tilde(zeta)^f)^2) - frac(1, 2)) <= frac(abs(gamma_w^f), 2 sigma_(w,f)^2), quad abs(frac(Var_(i,j) (epsilon_(i j)^f), sigma_(w,f)^2 sigma_(zeta,f)^2) - frac(1, 2)) <= frac(abs(gamma_zeta^f), 2 sigma_(zeta,f)^2).
    $
] <cor:proof-plane-bounds>

*Demostración.* En la @prop:proof-plane-closed-forms, la diferencia entre el doble de cada varianza y su cota es una parte real. Su módulo está acotado, respectivamente, por
$
  abs(tilde(w)^f)^2 abs(gamma_zeta^f), quad abs(gamma_w^f) abs(tilde(zeta)^f)^2, quad abs(gamma_w^f) abs(gamma_zeta^f).
$
Por el @lem:proof-moments, cada pseudovarianza en módulo es a lo más la varianza correspondiente, de modo que cada diferencia en módulo es a lo más la propia cota. Esto prueba las tres cotas superiores, incluso si alguna vale cero. Cuando son positivas se divide cada expresión por el doble de su cota. En la tercera se usa además $abs(gamma_w^f)<=sigma_(w,f)^2$.

#proposition[cotas para las distancias y el ratio posicional][Para todo plano $f in [F]$:
  + *Distancias.* Bandas permitidas para las distancias (izquierda) y cotas superiores que se deducen de cada banda (derecha):
      $ abs(d(A^f, cal(P))^2 - frac(1, 2) sigma_(w,f)^2) & <= frac(1, 2) abs(gamma_w^f), & quad d(A^f, cal(P))^2 & <= sigma_(w,f)^2, \
      abs(d(A^f, cal(S))^2 - frac(1, 2) EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2) & <= frac(1, 2) EE_i [abs(w_i^f)^2] abs(gamma_zeta^f), & quad d(A^f, cal(S))^2 & <= EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2, \
      abs(d(A^f, cal(P) + cal(S))^2 - frac(1, 2) sigma_(w,f)^2 sigma_(zeta,f)^2) & <= frac(1, 2) abs(gamma_w^f) abs(gamma_zeta^f), & quad d(A^f, cal(P) + cal(S))^2 & <= sigma_(w,f)^2 sigma_(zeta,f)^2. $
  + *Ratio posicional.* Si $A^f$ no es constante y $sigma_(w,f)^2, sigma_(zeta,f)^2 > 0$, entonces:
    $
      frac(EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 - abs(gamma_zeta^f)), EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 - abs(gamma_zeta^f)) + sigma_(w,f)^2 + abs(gamma_w^f)) <= P_h^f <= frac(EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 + abs(gamma_zeta^f)), EE_i [abs(w_i^f)^2] (sigma_(zeta,f)^2 + abs(gamma_zeta^f)) + sigma_(w,f)^2 - abs(gamma_w^f)).
    $
] <prop:proof-behavior-bounds>

*Demostración.* En las distancias de la @prop:proof-plane-closed-forms se acota otra vez cada parte real por el módulo. Por la desigualdad triangular,
$
  abs(EE_j [(zeta_j^f)^2])<=1, quad abs(EE_i [(w_i^f)^2])<=EE_i [abs(w_i^f)^2].
$
Se obtienen así las tres bandas. Reemplazar cada pseudovarianza en módulo por la varianza da los extremos superiores de la derecha.

Para $x,y>=0$ con $x+y>0$, el cociente $x/(x+y)$ crece en $x$ y decrece en $y$, como se comprueba multiplicando en cruz. Por la @prop:proof-distance-to-pure se toma $x=d(A^f,cal(S))^2$ e $y=d(A^f,cal(P))^2$. El mínimo de la banda para el cociente usa el extremo inferior de $x$ y el superior de $y$. El máximo usa los extremos opuestos. En ambos casos el extremo superior es positivo por las hipótesis y se cancela el factor $1/2$.

#corollary[planos lentos y extremos puros][Para un plano no constante con $sigma_(w,f)^2>abs(gamma_w^f)$,
$
  P_h^f <= frac(2 EE_i [abs(w_i^f)^2] sigma_(zeta,f)^2,sigma_(w,f)^2-abs(gamma_w^f)).
$
Si esta cota tiende a cero, $b_h^f -> (0,1,0)$. Además, $tilde(w)^f=0$ implica $p^f=0$, y $sigma_(w,f)^2=0$ implica $s^f=epsilon^f=0$.] <cor:proof-slow>

*Demostración.* Por la @prop:proof-behavior-bounds, el numerador del ratio está acotado por el producto del presupuesto y la varianza de fase y el denominador es al menos $d(A^f,cal(P))^2>=(sigma_(w,f)^2-abs(gamma_w^f))/2$. Como $(b_h^f)_1+(b_h^f)_3=(1+(b_h^f)_3) P_h^f<=2 P_h^f$, si el ratio tiende a cero ambas coordenadas se anulan en el límite. Las dos implicaciones se leen en el @cor:proof-plane-bounds.

Si ambas pseudovarianzas se anulan, las bandas de la @prop:proof-behavior-bounds se reducen a sus centros. Al sustituirlos en el ratio y dividir por la mitad del presupuesto se obtiene exactamente
$
  P_h^f=frac(sigma_(zeta,f)^2,sigma_(zeta,f)^2+frac(sigma_(w,f)^2,EE_i [abs(w_i^f)^2])).
$
La pequeña dispersión de las fases por sí sola no garantiza un ratio pequeño. Por ejemplo, con keys iguales y un plano no constante el ratio vale 1. Para construir así un máximo en la distancia $u_0 in {0,...,T-1}$, basta tomar $theta_f:=pi/T$, $q^f:=1$ y $k^f (x):=e^(iu u_0 theta_f)$. El aporte a distancia $d$ es $cos((d-u_0) theta_f)$, igual a 1 solo en $u_0$ entre las distancias de 0 a $T-1$. Con $u_0>=1$ esto resuelve `shift`. El caso $u_0=0$ corresponde a la propia query, fuera del contexto de esa tarea.

#corollary[factores simbólicos colineales][Si $k^f (x) = b^f + a_K (x) v_K^f$ para todo $x$, con $b^f, v_K^f in CC$ y $a_K (x) in RR$, entonces, con $u^f := q^f overline(v_K^f)$ y $circle(a)_i := a_K (x_i) - EE_t [a_K (x_t)]$:
  $
    circle(w)_i^f = circle(a)_i u^f, quad s_i^f + epsilon_(i j)^f = circle(a)_i Re[u^f zeta_j^f], quad abs(gamma_w^f) = sigma_(w,f)^2.
  $] <cor:proof-collinear-factors>

*Demostración.* Como $a_K$ es real, $w_i^f=q^f overline(b^f)+a_K (x_i) u^f$. Al centrar se elimina el primer término. Sustituir en el residuo respecto de $cal(P)$ de la @prop:proof-plane-closed-forms da la segunda identidad. Finalmente,
$
  gamma_w^f=(u^f)^2 EE_i [circle(a)_i^2], quad sigma_(w,f)^2=abs(u^f)^2 EE_i [circle(a)_i^2],
$
de donde sigue la igualdad de módulos.

Si las dos filas de la proyección lineal son colineales, son múltiplos de un vector común. Su producto interno con $x$ da $a_K (x)$ y los dos multiplicadores forman $v_K^f$, con $b^f=0$. Si lo mismo ocurre en la query, con escala $a_Q$ y vector $v_Q^f$, por el @lem:proof-rotation el aporte es
$
  a_Q (x_T) a_K (x_i) abs(v_Q^f) abs(v_K^f) cos(arg v_Q^f-arg v_K^f+(T-j) theta_f).
$
Para escalas de producto positivo y vectores no nulos el máximo continuo se alcanza al anular el ángulo módulo $2 pi$. Entre distancias enteras disponibles se elige la de menor separación angular respecto de ese máximo, pues el coseno decrece en $[0,pi]$.

== Longitud y geometría

Si el presupuesto es positivo se define $Phi^f:=frac(d(A^f,cal(S))^2,EE_i [abs(w_i^f)^2])$. Si es cero, todos los factores simbólicos se anulan y el plano es nulo.

#corollary[dependencia de la longitud del contexto][Sea $f in [F]$ un plano de frecuencia $theta_f in (0, pi)$ con $EE_i [abs(w_i^f)^2] > 0$. Entonces:
  $
    abs(Phi^f - frac(1, 2) sigma_(zeta,f)^2) <= frac(1, 2) abs(gamma_zeta^f).
  $
  En particular:
  + *Contextos cortos.* $Phi^f < frac(pi^2, 3) v_(T-1) (theta_f)^2$.
  + *Contextos largos.* $Phi^f -> frac(1, 2)$ cuando $T -> infinity$.
] <cor:proof-context-length>

*Demostración.* Se divide la segunda banda de la @prop:proof-behavior-bounds por el presupuesto. En particular, $0<=Phi^f<=sigma_(zeta,f)^2$. Para acotar esta última cantidad se compara cada fase con la del centro del contexto. Por el @lem:proof-moments, la media minimiza la distancia cuadrática a una constante. Por tanto,
$
  sigma_(zeta,f)^2 &<= EE_j [abs(e^(iu (T-j) theta_f)-e^(iu T theta_f/2))^2] \
  &<= theta_f^2 EE_j [(j-T/2)^2]=theta_f^2 frac((T-1)^2-1,12).
$
La segunda desigualdad usa la cota de la cuerda del @cor:proof-residual y la igualdad se obtiene con las sumas de la @prop:proof-small-interaction. Reemplazar $(T-1)^2-1$ por $(T-1)^2$ aumenta estrictamente la cota y da $frac(pi^2,3) v_(T-1) (theta_f)^2$. En el otro extremo, por el @cor:proof-phase-limit el centro de la banda tiende a $1/2$ y su semiancho a cero.

#corollary[promedio sobre entradas][Cuando se promedian las distancias cuadráticas y los presupuestos antes de dividir, los extremos de la banda para $Phi^f$ se promedian con pesos proporcionales al presupuesto de cada entrada, siempre que el presupuesto medio sea positivo.] <cor:proof-average>

*Demostración.* Para cada entrada se multiplican las dos desigualdades del @cor:proof-context-length por su presupuesto. Si este se anula, los tres términos son cero por la @prop:proof-behavior-bounds. Al sumar y dividir por la suma de presupuestos se obtienen los pesos indicados. Para una misma frecuencia y longitud los extremos son comunes y la banda se conserva.

Se identifica $w_i^f$ con el vector $u_i:=(Re[w_i^f],-Im[w_i^f])^top$ y $zeta_j^f$ con $z_j:=(cos((T-j) theta_f),sin((T-j) theta_f))^top$. El signo en $u_i$ asegura $u_i^top z_j=Re[w_i^f zeta_j^f]$.

#proposition[forma matricial de la dependencia posicional][Para todo plano $f in [F]$, sean $M^f := EE_i [u_i u_i^top] in cal(M)_2(RR)$ el segundo momento de los factores simbólicos y $Sigma^f := EE_j [(z_j - tilde(z)) (z_j - tilde(z))^top] in cal(M)_2(RR)$ la covarianza de las fases, con $tilde(z) := EE_j [z_j]$. Entonces:
  + *Traza.* $d(A^f, cal(S))^2 = tr(M^f Sigma^f)$, con $tr(M^f) = EE_i [abs(w_i^f)^2]$ y $tr(Sigma^f) = sigma_(zeta,f)^2$.
  + *Espectro de las fases.* Los valores propios de $Sigma^f$ son $frac(1, 2) (sigma_(zeta,f)^2 plus.minus abs(gamma_zeta^f))$.
  + *Banda.* En consecuencia,
    $
      frac(1, 2) (sigma_(zeta,f)^2 - abs(gamma_zeta^f)) EE_i [abs(w_i^f)^2] <= d(A^f, cal(S))^2 <= frac(1, 2) (sigma_(zeta,f)^2 + abs(gamma_zeta^f)) EE_i [abs(w_i^f)^2],
    $
    que es la cota del @cor:proof-context-length.
] <prop:proof-trace-form>

*Demostración.* Restar la media de cada fila deja $u_i^top (z_j-tilde(z))$. Por la @prop:proof-distance-to-pure, al elevar al cuadrado y promediar primero en $j$ se obtiene
$
  d(A^f,cal(S))^2=EE_i [u_i^top Sigma^f u_i]=EE_i [tr(u_i u_i^top Sigma^f)]=tr(M^f Sigma^f).
$
En efecto, la traza de $a b^top$ es $sum_k a_k b_k=b^top a$. Con $a=b$ se obtiene la norma al cuadrado, lo que da las dos trazas del enunciado al promediar.

La @prop:proof-pseudovariance-pca aplicada a $circle(zeta)_j^f$ da los valores propios de $Sigma^f$. En sus ejes principales, $u_i^top Sigma^f u_i$ es la suma de los cuadrados de las coordenadas de $u_i$ multiplicados por sus respectivos valores propios. Reemplazar ambos por el menor o por el mayor da las cotas tras promediar, pues $EE_i [norm(u_i)^2]=tr(M^f)$.

#corollary[reescalado de la frecuencia][Si se reemplazan $N:=T-1$ posiciones por $Z N$ posiciones y $theta_f$ por $theta_f/Z$, con $Z>=1$ entero, la media y la pseudovarianza de fase cambian a lo más en $theta_f$ y $4 theta_f$, respectivamente. La varianza cambia a lo más en $2 theta_f$.] <cor:proof-scaling>

*Demostración.* Se agrupan las distancias nuevas en bloques de $Z$. A la distancia original $n$ le corresponden $Z(n-1)+r$ para $r in [Z]$. Sus ángulos difieren de $n theta_f$ en $(1-r/Z) theta_f$ en módulo. La cota de la cuerda del @cor:proof-residual limita el cambio medio por $theta_f$ y el de las fases al cuadrado por $2 theta_f$. Para dos medias $a,b$ de módulo a lo más 1 se tiene $abs(a^2-b^2)<=2 abs(a-b)$ y $abs(abs(a)^2-abs(b)^2)<=2 abs(a-b)$. Al restar el cuadrado de la media o su módulo al cuadrado según el @lem:proof-moments se obtienen las otras dos cotas. Si se conservan los factores simbólicos, la @prop:proof-plane-closed-forms da también un cambio de a lo más $3 theta_f$ en $Phi^f$, pues $abs(EE_i [(w_i^f)^2])<=EE_i [abs(w_i^f)^2]$.

== Agregación

En los límites de esta sección se mantienen fijos $F$ y las frecuencias $theta_f in (0,pi)$. La exclusión de cero es necesaria para que todas las medias de fase tiendan a cero.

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
] <prop:proof-plane-aggregation>

*Demostración.* Por Cauchy y Schwarz cada módulo en $m_(f g)$ está acotado por $sigma_(zeta,f) sigma_(zeta,g)$, pues conjugar no cambia el módulo. Para constantes complejas $a,b$, el @lem:proof-moments da
$
  2 EE_j [Re[a circle(zeta)_j^f] Re[b circle(zeta)_j^g]]
  &= Re[a overline(b) EE_j [circle(zeta)_j^f overline(circle(zeta)_j^g)]] \
  &quad + Re[a b EE_j [circle(zeta)_j^f circle(zeta)_j^g]].
$
Por tanto, el promedio del producto está acotado en módulo por $abs(a) abs(b) m_(f g)$. Con $a=tilde(w)^f$ y $b=tilde(w)^g$ esto prueba la cota posicional, pues las componentes son centradas. Para la interacción se toman $a=circle(w)_i^f$, $b=circle(w)_i^g$ y se promedia en $i$. Por Cauchy y Schwarz el promedio de $abs(a) abs(b)$ es a lo más $sigma_(w,f) sigma_(w,g)$. Para la componente simbólica se aplica directamente la misma desigualdad a $s_i^f,s_i^g$ y se usan las cotas del @cor:proof-plane-bounds.

Al desarrollar los productos centrados de las fases se obtiene
$
  EE_j [circle(zeta)_j^f overline(circle(zeta)_j^g)] &= EE_j [e^(iu (T-j)(theta_f-theta_g))]-tilde(zeta)^f overline(tilde(zeta)^g), \
  EE_j [circle(zeta)_j^f circle(zeta)_j^g] &= EE_j [e^(iu (T-j)(theta_f+theta_g))]-tilde(zeta)^f tilde(zeta)^g.
$
Si las frecuencias son distintas, su diferencia y su suma son no nulas y de módulo menor que $2 pi$. Por la @prop:proof-phase-moments y la @prop:proof-dirichlet ambas medias de exponenciales tienden a cero. Los productos de medias también por el @cor:proof-phase-limit. Así $m_(f g)->0$.

Con momentos simbólicos acotados y frecuencias distintas dos a dos, las tres cotas de covarianza tienden a cero. Por linealidad de las componentes, al desarrollar el cuadrado se tiene
$
  Var_j (p_j)=frac(1,d_h) sum_(f=1)^F Var_j (p_j^f)+frac(2,d_h) sum_(1<=f<g<=F) Cov_j (p_j^f,p_j^g).
$
Para $s$ y $epsilon$ se obtiene la misma identidad sobre sus índices respectivos. Hay un número fijo de pares, de modo que la segunda suma tiende a cero en los tres casos. Sumar las identidades de $p$ y $epsilon$, o las de $s$ y $epsilon$, da los límites de las distancias por la @prop:proof-distance-to-pure.

En ausencia de términos cruzados el denominador de $P_h$ vale $Lambda/d_h$. Si $Lambda^f=0$, ambas distancias de ese plano son cero. Para los demás planos $d(A^f,cal(S))^2=Lambda^f P_h^f$. Al sumar y dividir por $Lambda$ se obtiene el promedio ponderado.

#lemma[cocientes con denominador separado de cero][Sean $x_T,y_T,u_T,v_T$ reales con $0<=u_T<=v_T$ y $v_T>=c>0$. Si $x_T-u_T -> 0$ e $y_T-v_T -> 0$, entonces $y_T>0$ para $T$ suficientemente grande y $x_T/y_T-u_T/v_T -> 0$.] <lem:proof-quotients>

*Demostración.* Para $T$ suficientemente grande, $abs(y_T-v_T)<=c/2$, luego $y_T>=c/2$. Al restar $u_T/v_T$ y usar $u_T/v_T<=1$ se obtiene
$
  abs(frac(x_T,y_T)-frac(u_T,v_T))=frac(abs((x_T-u_T)-(u_T/v_T)(y_T-v_T)),y_T)<=frac(2,c)(abs(x_T-u_T)+abs(y_T-v_T)) -> 0.
$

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
] <cor:proof-long-contexts>

*Demostración.* Por el @cor:proof-phase-limit, $tilde(zeta)^f -> 0$, $sigma_(zeta,f)^2 -> 1$ y $gamma_zeta^f -> 0$. En las fórmulas de la @prop:proof-plane-closed-forms, todos los factores simbólicos que multiplican estos momentos están acotados, pues $abs(gamma_w^f)<=sigma_(w,f)^2$. Por tanto,
$
  Var_j (p_j^f)-frac(abs(tilde(w)^f)^2,2) -> 0, quad Var_i (s_i^f) -> 0, quad Var_(i,j) (epsilon_(i j)^f)-frac(sigma_(w,f)^2,2) -> 0.
$
Para el cabezal con frecuencias distintas, por la @prop:proof-plane-aggregation las covarianzas desaparecen en el límite. Así, al sumar las tres relaciones por separado y dividir por $d_h$, se obtiene
$
  Var_j (p_j)-frac(1,2 d_h) sum_f abs(tilde(w)^f)^2 -> 0, quad Var_i (s_i) -> 0, quad Var_(i,j) (epsilon_(i j))-frac(1,2 d_h) sum_f sigma_(w,f)^2 -> 0.
$

En ambos casos se llega a una terna de varianzas que difiere de $(a,0,b)$ en cantidades que tienden a cero. Para el plano, $a:=abs(tilde(w)^f)^2/2$ y $b:=sigma_(w,f)^2/2$. Para el cabezal se suman los respectivos valores sobre $f$ y se divide por $d_h$. En el primer caso $a+b>=c/2$ y en el segundo $a+b>=c/(2 d_h)$. Por la @prop:proof-variance-decomposition la varianza total difiere de $a+b$ en una cantidad que tiende a cero. El @lem:proof-quotients permite entonces dividir cada coordenada por el total, lo que da las dos fórmulas para el comportamiento.

Para los ratios, la suma de la varianza posicional y la de interacción se aproxima a $a+b$, y la suma de la simbólica y la de interacción a $b$. Su suma se aproxima a $a+2b>=a+b$. El mismo lema da los cocientes $(a+b)/(a+2b)$ y $b/(a+2b)$. El primero es $1/2+a/(2(a+2b))=1-b/(a+2b)$, de donde se leen los intervalos y los casos extremos. Para el cabezal, al ponderar cada cociente por su denominador se suman los numeradores y los denominadores por separado. Los planos de presupuesto cero no contribuyen.

#corollary[alcance de la aproximación][Bajo las hipótesis respectivas del @cor:proof-long-contexts, todo valor de acumulación del ratio posicional es al menos $1/2$. Si los momentos simbólicos convergen, también lo hacen los ratios. La acotación por sí sola no garantiza esa convergencia.] <cor:proof-oscillation>

*Demostración.* La primera conclusión sigue de la cota inferior del cociente y del error que tiende a cero. Para la segunda basta tomar límites en los cocientes, cuyos denominadores están separados de cero. Para la última, se toma un solo plano de frecuencia fija en $(0,pi)$ y $N:=T-1>=2$. Se elige $w_i^1:=(-1)^i$ para $N$ par y $w_i^1:=1+(-1)^i$ para $N$ impar. Estos valores se realizan con query 1 y keys reales. Para $N$ par la media es cero y la varianza 1. Para $N$ impar la media es $1-1/N$ y la varianza $1-1/N^2$, pues sumar una constante conserva la varianza. Se cumplen ambas hipótesis de acotación, pero los ratios posicionales del plano y del cabezal tienden a $1/2$ por los pares y a $2/3$ por los impares.

= Supresión de la rotación

== Costo en los logits

#lemma[absorción de la proyección de key][Sean $W_K=W_"up" W_"down"$, $k(x_j)=W_K x_j$ y $Omega_u$ la matriz diagonal por bloques que rota el plano $f$ en $u theta_f$. Con dimensiones compatibles se cumple
$
  inner(Omega_T q,Omega_j k(x_j))=inner(W_"up"^top Omega_(T-j) q,W_"down" x_j).
$
La contribución de los planos sin rotación al primer vector se puede calcular una vez por query.] <lem:proof-absorption>

*Demostración.* Pasar la rotación de la key al otro lado del producto introduce su transpuesta, que rota cada plano en el ángulo opuesto. Así $Omega_j^top Omega_T=Omega_(T-j)$. Se sustituye la factorización y se pasa también $W_"up"$ al primer vector. En cada bloque sin rotación $Omega_(T-j)$ actúa como la identidad, independientemente de $j$. Si los values tienen la forma $W_"up"^V W_"down" x_j$, por distributividad la salida con proyección $W_O$ es $(W_O W_"up"^V) sum_(j=0)^T alpha_j W_"down" x_j$, por lo que basta promediar los mismos vectores latentes.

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
] <prop:proof-removal-cost>

*Demostración.* Al quitar la rotación, cada fase del plano editado pasa a valer 1. En consecuencia se resta su aporte original y se suma $frac(Re[w_i^f],sqrt(d_h))$, lo que da $tilde(A)$. Para calcular el cambio se interpone la media de fila de cada plano,
$
  A^f_(i j)-Re[w_i^f] &= A^f_(i j)-Re[w_i^f tilde(zeta)^f]+Re[w_i^f (tilde(zeta)^f-1)] \
  &= p_j^f+epsilon_(i j)^f+chi_i^f.
$
Al sumar con el factor $1/sqrt(d_h)$, los dos primeros términos dan el residuo de proyectar $A^(cal(U))$ sobre $cal(S)$ por la @prop:proof-distance-to-pure. El último da $chi_i$, constante en cada fila y por ello ortogonal al residuo. El cuadrado medio es la suma de los dos cuadrados medios.

Para un solo plano el residuo se multiplica por $1/sqrt(d_h)$, luego su cuadrado medio se divide por $d_h$. Por la desigualdad triangular y el @cor:proof-residual,
$
  abs(tilde(zeta)^f-1)<=EE_j [abs(zeta_j^f-1)]<=EE_j [(T-j) theta_f]<=(T-1) theta_f.
$
Como $abs(chi_i^f)<=abs(w_i^f) abs(tilde(zeta)^f-1)$, elevar al cuadrado, promediar y dividir por $d_h$ prueba la cota. A su vez, el @cor:proof-context-length acota el primer término por $EE_i [abs(w_i^f)^2] ((T-1) theta_f)^2/(12 d_h)$. Si la frecuencia o el presupuesto es cero ambos términos se anulan directamente.

Para varios planos se desarrolla el cuadrado de la suma como una suma sobre pares ordenados $(f,g)$. Todo producto de $p_j^f$ por $epsilon_(i j)^g$ tiene media cero al promediar primero sobre $i$. Los productos de dos componentes posicionales y de dos interacciones dan sus covarianzas, pues están centradas. Las medias de los productos de desplazamientos se conservan completas, ya que $chi_i^f$ puede tener media no nula. Con el factor $1/d_h$ resulta $Gamma_(f g)$, simétrica por conmutatividad del producto. Para el conjunto unitario solo queda la diagonal.

#corollary[desplazamiento simbólico][El desplazamiento cumple
$
  EE_i [(chi_i^f)^2]=frac(1,2) (EE_i [abs(w_i^f)^2] abs(tilde(zeta)^f-1)^2+Re[EE_i [(w_i^f)^2] (tilde(zeta)^f-1)^2]).
$
Si $M^f$ es un múltiplo positivo de la identidad, para $T>=3$ y $(T-1) theta_f -> 0$ con $theta_f>0$,
$
  frac(EE_i [(chi_i^f)^2],d(A^f,cal(S))^2)-frac(3T,T-2) -> 0.
$] <cor:proof-shift-cost>

*Demostración.* La primera igualdad es el @lem:proof-moments para $w_i^f (tilde(zeta)^f-1)$. Si $M^f$ es escalar, las partes real e imaginaria de $w_i^f$ tienen iguales segundos momentos y producto medio cero. Por tanto $EE_i [(w_i^f)^2]=0$. Por la @prop:proof-plane-closed-forms el cociente se reduce a $abs(tilde(zeta)^f-1)^2/sigma_(zeta,f)^2$.

Sea $N:=T-1$. Al integrar $iu (e^(iu x)-1)$ entre 0 y $u>=0$ y usar la cota de la cuerda se obtiene $abs(e^(iu u)-1-iu u)<=u^2/2$. La media de fase menos 1 difiere entonces de $iu theta_f (N+1)/2$ en a lo más $(N theta_f)^2/2$. Su módulo al cuadrado dividido por $theta_f^2 (N+1)^2/4$ tiende a 1.

Para la varianza se usan dos distancias independientes $n,m$ uniformes en $[N]$. Desarrollar el módulo al cuadrado da
$
  sigma_(zeta,f)^2=frac(1,2) EE_(n,m) [abs(e^(iu n theta_f)-e^(iu m theta_f))^2].
$
Cada cuerda mide $2 abs(sin((n-m) theta_f/2))$. Para $n != m$ su cociente con $abs(n-m) theta_f$ tiende uniformemente a 1, pues todos los argumentos están acotados en módulo por $N theta_f/2 -> 0$. Los términos con $n=m$ son cero. Así, la varianza dividida por $theta_f^2 Var_n (n)=theta_f^2 (N^2-1)/12$ tiende a 1. Dividir ambas aproximaciones da $3(N+1)/(N-1)=3T/(T-2)$, acotado para $T>=3$. El factor se acerca a 3 cuando además crece el contexto.

== Selección de planos

#corollary[ganancia de devolver una rotación][Para $f in cal(U)$,
$
  C(cal(U))-C(cal(U) without {f})=2 sum_(g in cal(U)) Gamma_(f g)-Gamma_(f f).
$
Para el cabezal completo, $C([F])=d(A,cal(S))^2+EE_i [chi_i^2]$.] <cor:proof-gain>

*Demostración.* Por la @prop:proof-removal-cost se suprimen de la suma la fila y la columna de $f$. Ambas suman lo mismo y la diagonal se ha contado dos veces. La segunda igualdad usa $A^([F])=A$. En los logits del contexto, restar la constante $EE_i [chi_i]$ de todos los desplazamientos deja intacto el reparto relativo por el @cor:proof-attention.

#proposition[asignación con costos aditivos][Si el costo predicho es la suma de los puntajes de los planos que pierden la rotación, a cuota fija es óptimo conservar los de mayor puntaje. Si cada capa tiene el mismo número de cabezales KV y se exige una cuota común a todos los cabezales KV de una misma capa, es óptimo partir de la cuota mínima y asignar cada incremento a la capa de mayor ganancia disponible, para todo presupuesto factible.] <prop:proof-allocation>

*Demostración.* Conservar un plano evita su costo. Si se conserva uno de menor puntaje que otro descartado, intercambiarlos aumenta el costo evitado. Repetir hasta agotar estas inversiones da la regla de ordenación, tanto para una cuota global como para una cuota fija en cada cabezal.

En cada capa se ordenan de mayor a menor los puntajes de cada cabezal KV. Al pasar de una cuota $k$ a $k+1$, la ganancia es la suma de los puntajes de rango $k+1$ en esos cabezales. Es no creciente en $k$ por ser suma de sucesiones no crecientes. Cada incremento consume el mismo número de planos. En cada capa toda ganancia posterior es a lo más la siguiente disponible, así que el mayor incremento disponible es también el mayor entre todos los pendientes. Por inducción se obtienen las mayores ganancias posibles en el número permitido de incrementos, respetando el orden de cada capa.

Para la regla del costo los puntajes individuales son $Gamma_(f f)$ al omitir los términos entre planos distintos. Si también se omite el desplazamiento, quedan $d(A^f,cal(S))^2/d_h$. La @prop:proof-removal-cost muestra que omitir solo el desplazamiento del conjunto siempre subestima el costo o lo deja igual. Al descartar covarianzas se pierde esa garantía, pues pueden tener ambos signos.

#bibliography("/docs/references.bib", style: "apa")
