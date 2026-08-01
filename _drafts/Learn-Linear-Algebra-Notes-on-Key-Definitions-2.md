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

* **Real Spectral Theorem**: suppose $F = R$ and $T \in \mathcal{L}(V)$. Then the following are equivalent:
  * $T$ is **self-adjoint**
  * $T$ has a diagonal matrix with respect to some orthonormal basis of $V$
  * $V$ has an orthonormal basis consisting of eigenvectors of $T$

* **Complex Spectral Theorem**: Suppose $F = \mathbb{C}$ and $T \in \mathcal{L}(V)$. Then the following are equivalent:
  * $T$ is **normal**
  * $T$ has a diagonal matrix with respect to some orthonormal basis of $V$
  * $V$ has an orthonormal basis consisting of eigenvectors of $T$

* **Positive operator**: An operator $T \in \mathcal{L}(V)$ is called **positive** if $T$ is self-adjoint and $\langle Tv, v \rangle \geq 0$ for every $v \in V$. The following are equivalent:
  * $T$ is a **positive operator**
  * $T$ is self-adjoint and every eigenvalue of $T$ is nonnegative
  * With respect to some orthonormal basis of $V$, $T$ has a diagonal matrix whose diagonal entries are all nonnegative real numbers
  * $T$ has a positive square root
  * $T = S^*S$ for some $S \in \mathcal{L}(V)$

* **Square Root**: An operator $S \in \mathcal{L}(V)$ is called a **square root** of $T \in \mathcal{L}(V)$ if $S^2 = T$.
  * Every positive operator has a unique positive square root.
  * For $T$ a positive operator, the unique positive square root of $T$ is denoted by $\sqrt{T}$.

* **$T$ positive and $\langle Tv, v \rangle = 0$ for every $v \in V$ $\implies$ $T = 0$**

* **Isometry**: A linear map $S \in \mathcal{L}(V, W)$ is called an **isometry** if $\|Sv\| = \|v\|$ for every $v \in V$. In other words, a linear map is an isometry if it preserves the norm. The following are equivalent:
  * $S$ is an **isometry**
  * $\langle Sv, Sw \rangle = \langle v, w \rangle$ for every $v, w \in V$
  * $S^*S = I$

* **Unitary operator**: An operator $S \in \mathcal{L}(V)$ is called **unitary** if $S$ is an invertible isometry. The following are equivalent:
  * $S$ is a **unitary operator**
  * $$S^*S = SS^* = I$$
  * $S$ is invertible and $S^{-1} = S^*$
  * $S^*$ is unitary operator

* **Eigenvalues of unitary operators have absolute value 1**

* **Unitary Matrix**: An $n$-by-$n$ matrix is called **unitary** if its columns form an orthonormal list in $\mathbb{F}^n$.

* **QR Factorization**: Suppose $A$ is a square matrix with linearly independent columns. Then there exist unique matrices $Q$ and $R$ such that $Q$ is unitary, $R$ is upper-triangular with only positive numbers on the diagonal, and

  $$A = QR$$

* **Positive Definite**: A matrix $B$ is called **positive definite** if $B$ is self-adjoint and

  $$\langle Bx, x \rangle > 0$$

  for every nonzero $x \in \mathbb{F}^n$.

* **Cholesky Factorization**: Suppose $B$ is a positive definite matrix. Then there exists a unique upper-triangular matrix $R$ with only positive numbers on the diagonal such that

  $$B = R^*R$$

* **Singular Values**: Suppose $T \in \mathcal{L}(V, W)$. The **singular values** of $T$ are the nonnegative square roots of the eigenvalues of $T^*T$, listed in decreasing order, each included as many times as the dimension of the corresponding eigenspace.

* **Singular Value Decomposition**: Suppose $T \in \mathcal{L}(V, W)$ and the positive singular values of $T$ are $s_1, \ldots, s_m$. Then there exist orthonormal bases $e_1, \ldots, e_n$ of $V$ and $f_1, \ldots, f_m$ of $W$ such that

  $$Tv = s_1 \langle v, e_1 \rangle f_1 + \cdots + s_m \langle v, e_m \rangle f_m$$

* **Matrix version of SVD**: Suppose $A$ is an $M$-by-$n$ matrix of rank $m \ge 1$. Then there exist an $M$-by-$m$ matrix $B$ with orthonormal columns, an $m$-by-$m$ diagonal matrix $D$ with positive diagonal entries, and an $n$-by-$m$ matrix $C$ with orthonormal columns such that

  $$A = BDC^*$$

* **Upper bound for $$\|Tv\|$$**: Suppose $T \in \mathcal{L}(V, W)$. Let $s_1$ be the largest singular value of $T$. Then

  $$\|Tv\| \le s_1 \|v\|$$

* **Norm of a linear map**: Suppose $T \in \mathcal{L}(V, W)$. The **norm** of $T$, denoted by $\|T\|$, is defined by

  $$\|T\| = \max \{\|Tv\| : v \in V \text{ and } \|v\| \le 1\}$$

  * **$$\|T^*\| = \|T\|$$**

* **Best approximation by linear map whose range has dimension $\le k$**: Suppose $T \in \mathcal{L}(V, W)$ and $s_1, \ldots, s_m$ are the positive singular values of $T$. Suppose $1 \le k < m$. Then

  $$\min \{\|T - S\| : S \in \mathcal{L}(V, W) \text{ and } \dim range(S) \le k\} = s_{k+1}$$

  Furthermore, if

  $$Tv = s_1 \langle v, e_1 \rangle f_1 + \cdots + s_m \langle v, e_m \rangle f_m$$

  is a singular value decomposition of $T$ and $T_k$ is defined by

  $$T_kv = s_1 \langle v, e_1 \rangle f_1 + \cdots + s_k \langle v, e_k \rangle f_k$$

  then $\dim \text{range}(T_k) = k$ and $$\|T - T_k\| = s_{k+1}$$.

* **Polar Decomposition**: Suppose $T \in \mathcal{L}(V)$. Then there exists a unitary operator $S \in \mathcal{L}(V)$ such that $T = S \sqrt{T^*T}$

* **Equality in the sequence of null spaces**: Suppose $T \in \mathcal{L}(V)$ and $m$ is a nonnegative integer such that

  $$null(T^m) = null(T^{m+1})$$

  Then $$null(T^k) = null(T^m)$$ for every $k \ge m$

  * Null spaces stop growing after a finite number of steps.
  * $V = null(T^m) \oplus range(T^m)$

* **Generalized eigenvectors**: Suppose $T \in \mathcal{L}(V)$ and $\lambda$ is an eigenvalue of $T$. A nonzero vector $v \in V$ is called a **generalized eigenvector** of $T$ corresponding to $\lambda$ if $(T - \lambda I)^k v = 0$ for some positive integer $k$.
  * There is a basis of $V$ consisting of generalized eigenvectors of $T$, given $\mathbb{F} = \mathbb{C}$.
  * Generalized eigenvectors corresponding to distinct eigenvalues are linearly independent.

* **Nilpotent operator**: An operator $T \in \mathcal{L}(V)$ is called **nilpotent** if $T^k = 0$ for some positive integer $k$.
  * If $T$ is nilpotent, then $0$ is the only eigenvalue of $T$.
  * The minimal polynomial of a nilpotent operator is $z^m$ for some positive integer $m$.

* **Generalized eigenspace**: Suppose $T \in \mathcal{L}(V)$ and $\lambda$ is an eigenvalue of $T$. The **generalized eigenspace** of $T$ corresponding to $\lambda$ is defined by

  $$G(\lambda, T) = \{v \in V : (T - \lambda I)^k v = 0 \text{ for some positive integer } k\}$$

  Thus $$G(\lambda, T)$$ is the set of all generalized eigenvectors corresponding to $\lambda$, together with the zero vector.

  * $G(\lambda, T) = null((T - \lambda I)^{\dim V})$
  * $$G(\lambda, T)$$ is invariant under $T$
  * $$(T - \lambda I)\|_{G(\lambda, T)}$$ is nilpotent
  * $V = G(\lambda_1, T) \oplus \cdots \oplus G(\lambda_m, T)$

* **Multiplicity**: Suppose $T \in \mathcal{L}(V)$. The multiplicity of an eigenvalue $\lambda$ of $T$ is defined to be the dimension of the generalized eigenspace $G(\lambda, T)$.
  * Algebraic multiplicity of $\lambda = \dim null(T - \lambda I)^{\dim V} = \dim G(\lambda, T)$
  * Geometric multiplicity of $\lambda = \dim null(T - \lambda I) = \dim E(\lambda, T)$

* **Characteristic polynomial**: Suppose $T \in \mathcal{L}(V)$. Let $\lambda_1, \ldots, \lambda_m$ denote the distinct eigenvalues of $T$, with multiplicities $d_1, \ldots, d_m$. The polynomial

  $$(z - \lambda_1)^{d_1} \cdots (z - \lambda_m)^{d_m}$$

  is called the **characteristic polynomial** of $T$.

* **Cayley-Hamilton Theorem**: Suppose $T \in \mathcal{L}(V)$ and $q$ is the characteristic polynomial of $T$. Then $q(T) = 0$.

* **Multiplicity of an eigenvalue equals number of times on the diagonal**: Suppose $T \in \mathcal{L}(V)$ and $\lambda$ is an eigenvalue of $T$. Then the multiplicity of $\lambda$ equals the number of times $\lambda$ appears on the diagonal of any upper-triangular matrix representing $T$.

* **Square roots of operators**
  * Suppose $T \in \mathcal{L}(V)$ is nilpotent. Then $I + T$ has a square root.
  * Suppose $V$ is a complex vector space and $T \in \mathcal{L}(V)$ is invertible. Then $T$ has a square root.

* **Jordan Form**: Suppose $V$ is a complex vector space and $T \in \mathcal{L}(V)$. Then there exists a basis of $V$ with respect to which the matrix of $T$ has the form

  $$\begin{pmatrix} J_1 & 0 & \cdots & 0 \\ 0 & J_2 & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & J_m \end{pmatrix}$$

  where each $J_k$ is a Jordan block

  $$J_k = \begin{pmatrix} \lambda_k & 1 & 0 & \cdots & 0 \\ 0 & \lambda_k & 1 & \cdots & 0 \\ \vdots & \vdots & \vdots & \ddots & 1 \\ 0 & 0 & 0 & \cdots & \lambda_k \end{pmatrix}$$

* **Trace of a matrix**: Suppose $A$ is an $n$-by-$n$ matrix. The **trace** of $A$, denoted by $\operatorname{tr} A$, is defined to be the sum of the diagonal entries of $A$.
  * $\operatorname{tr} AB = \operatorname{tr} BA$
  * trace of matrix of operator is independent of the choice of basis

* **Trace of an operator**: Suppose $T \in \mathcal{L}(V)$. The **trace** of $T$, denoted by $\operatorname{tr} T$, is defined by

  $$\operatorname{tr} T = \operatorname{tr} M(T, (v_1, \ldots, v_n))$$

  where $(v_1, \ldots, v_n)$ is any basis of $V$.

  * On complex vector space, $\operatorname{tr} T$ equals the sum of the eigenvalues of $T$, counting multiplicities.
  * On complex vector space, $\operatorname{tr} T$ equals the negative of the coefficient of $z^{n-1}$ in the characteristic polynomial of $T$.
  * Suppose $V$ is an inner product space, $T \in \mathcal{L}(V)$, and $e_1, \ldots, e_n$ is an orthonormal basis of $V$. Then
    $$\operatorname{tr} T = \sum_{i=1}^n \langle T e_i, e_i \rangle.$$
  * $\operatorname{tr} T$ is linear functional and $\operatorname{tr} ST = \operatorname{tr} TS$ for every $S, T \in \mathcal{L}(V)$.
  * There do not exist operator $S, T \in \mathcal{L}(V)$ such that $ST - TS = I$.