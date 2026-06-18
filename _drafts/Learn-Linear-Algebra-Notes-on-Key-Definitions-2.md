---
layout: post
title:  "Learn Linear Algebra a Different Way - Notes on Key Definitions (2)"
categories: mathematics
mathjax: true
comments: true
---

This is the last post for keeping my learning notes on key definitions in Learn Linear Algebra a Different Way series. You can find the first and second posts here: [Notes on Key Definitions](https://wayne82.github.io/mathematics/2025/09/20/Learn-Linear-Algebra-Notes-on-Key-Definitions.html) and [Notes on Key Definitions (1)](https://wayne82.github.io/mathematics/2025/12/22/Learn-Linear-Algebra-Notes-on-Key-Definitions-1.html).

## The Key Definitions (Chapter 7~9)
* **Adjoint**: Suppose $T \in \mathcal{L}(V, W)$. The **adjoint** of $T$ is the function $T^* : W \to V$ such that

  $$\langle Tv, w \rangle = \langle v, T^*w \rangle$$
  
  for every $v \in V$ and every $w \in W$

  * **Adjoint of a linear map is a linear map**: If $T \in \mathcal{L}(V, W)$, then $T^* \in \mathcal{L}(W, V)$

* **Conjugate transpose**: The conjugate transpose of an $m$-by-$n$ matrix $A$ is the $n$-by-$m$ matrix $A^*$ obtained by interchanging the rows and columns and then taking the complex conjugate of each entry. In other words, if $j \in \{1, 2, \ldots, m\}$ and $k \in \{1, 2, \ldots, n\}$, then

  $$(A^*)_{k,j} = \overline{A_{j,k}}$$

  * **Matrix of the adjoint equals the conjugate transpose of matrix of $T$**:

  $$M(T^*) = M(T)^*$$

* **Self-adjoint**: An operator $T \in \mathcal{L}(V)$ is called **self-adjoint** if $T = T^*$

  > 📝 Note
  > A good analogy to keep in mind is that the adjoint on $\mathcal{L}(V)$ plays a role to that of the complex conjugate on $\mathbb{C}$. A complex number $z$ is real if and only if $z = \overline{z}$, thus a self-adjoint operator is analogous to a real number.

  * **every eigenvalue of a self-adjoint operator is real**
  * **$Tv$ is orthogonal to $v$ for all $v \in V$ $\iff$ $T = 0$, assuming $V$ is complex inner product space**
  * **$T$ is self-adjoint $\iff$ $\langle Tv, v \rangle$ is real for every $v \in V$**
  * **$T$ is self-adjoint and $\langle Tv, v \rangle = 0$ for every $v \in V$ $\iff$ $T = 0$**

  > 📝 Note
  > On a real inner product space $V$, a nonzero operator $T$ might satisfy $\langle Tv, v \rangle = 0$ for every $v \in V$. For example, if $V = \mathbb{R}^2$ and $T$ is the operator defined by $T(x,y) = (-y, x)$, then $\langle T(x,y), (x,y) \rangle = 0$ for every $(x,y) \in \mathbb{R}^2$, but $T$ is not the zero operator.

* **Normal Operator**: An operator on an inner product space is called normal if it commutes with its adjoint. In other words, an operator $T \in \mathcal{L}(V)$ is normal if $TT^* = T^*T$.

  * Every self-adjoint operator is normal, but not every normal operator is self-adjoint.

* **$T$ is normal if and only if $Tv$ and $T^*v$ have the same norm**:

  * $null(T) = null(T^*)$
  * $range(T) = range(T^*)$
  * $V = null(T) \oplus range(T)$
  * $T - \lambda I$ is normal for every $\lambda \in \mathbb{F}$
  * If $v \in V$ and $\lambda \in \mathbb{F}$, then $Tv = \lambda v$ if and only if $T^*v = \overline{\lambda}v$

* **The eigenvectors of a normal operator corresponding to distinct eigenvalues are orthogonal**
* **Suppose $F = \mathbb{C}$ and $T \in \mathcal{L}(V)$. Then $T$ is normal if and only if there exists self-adjoint operators A and B such that $T = A + iB$**

----

* **Spectral Theorem**
