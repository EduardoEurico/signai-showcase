<div align="center">

# 🧠 SignAI

### Inteligência artificial que reconhece sinais de Libras pela câmera e traduz para texto

**Comunicação acessível entre pessoas surdas e ouvintes, com uma câmera comum.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)

<img src="assets/01-home.jpg" alt="Página inicial do SignAI" width="900" />

</div>

> 🔒 **Repositório de vitrine.** O código-fonte e os modelos treinados do SignAI são privados, porque o projeto está sendo preparado como produto. Aqui estão a ideia, a arquitetura, as telas e o estado atual. Uma demonstração pode ser combinada pelo meu perfil do GitHub.

---

## Sumário

- [O problema](#o-problema)
- [A proposta](#a-proposta)
- [Telas](#telas)
- [Como o reconhecimento funciona](#como-o-reconhecimento-funciona)
- [Os modelos](#os-modelos)
- [Pipeline de dados](#pipeline-de-dados)
- [Arquitetura](#arquitetura)
- [Decisões técnicas](#decisões-técnicas)
- [Estado atual e próximos passos](#estado-atual-e-próximos-passos)
- [Contexto](#contexto)

---

## O problema

Cerca de 10 milhões de brasileiros têm algum grau de surdez, e a maior parte das pessoas ouvintes não sabe Libras. Intérpretes nem sempre estão disponíveis em atendimentos, escolas, hospitais e serviços públicos, e isso transforma tarefas simples em barreiras diárias.

## A proposta

O SignAI usa visão computacional e aprendizado de máquina para reconhecer sinais feitos diante de uma câmera comum, de notebook ou celular, e mostrar o significado em texto na hora. Sem luva, sensor ou equipamento especial.

A plataforma tem dois sentidos de comunicação:

- **Sinais para texto:** a pessoa surda sinaliza e o sistema mostra o que foi dito.
- **Texto para sinais:** a pessoa ouvinte digita uma frase e um avatar a apresenta em Libras.

---

## Telas

### Captura de sinais

A pessoa escolhe a webcam ou envia um vídeo, e o gesto reconhecido aparece logo abaixo da imagem.

<div align="center">
<img src="assets/04-captura-de-sinais.jpg" alt="Tela de reconhecimento de sinais" width="800" />
</div>

### Texto para sinais

A pessoa digita uma frase e um avatar a traduz para Libras. A tela também permite escolher o personagem e tem um tutorial rápido.

<div align="center">
<img src="assets/05-texto-para-sinais.jpg" alt="Tela de texto para sinais" width="800" />
</div>

### Acesso

| Login | Cadastro |
| :---: | :---: |
| <img src="assets/02-login.jpg" alt="Tela de login" /> | <img src="assets/03-cadastro.jpg" alt="Tela de cadastro" /> |

Cadastro, login e perfil com autenticação por token, além de recuperação de senha.

---

## Como o reconhecimento funciona

```mermaid
flowchart LR
    A[Webcam ou vídeo] --> B[Captura dos quadros<br/>no navegador]
    B --> C[API FastAPI]
    C --> D[MediaPipe Hands<br/>21 pontos por mão]
    D --> E[Vetor de coordenadas]
    E --> F{Tipo de sinal}
    F -->|pose parada| G[Random Forest]
    F -->|com movimento| H[LSTM bidirecional<br/>30 quadros]
    G --> I[Gesto reconhecido]
    H --> I
    I --> J[Texto na tela]
```

1. **Captura:** o navegador pega os quadros da webcam, ou de um vídeo enviado, e manda para a API.
2. **Extração de pontos:** o MediaPipe localiza 21 pontos de cada mão (pontas dos dedos, articulações e pulso).
3. **Vetor de coordenadas:** os pontos viram uma lista de números. O modelo não usa a imagem em si, só a posição das articulações, o que deixa o processamento leve e protege a privacidade de quem aparece na câmera.
4. **Classificação:** o vetor passa pelo modelo certo para o tipo de sinal.
5. **Resultado:** o nome do gesto volta para a tela.

---

## Os modelos

Libras tem sinais que são uma pose parada da mão e sinais que dependem do movimento. Por isso o SignAI usa dois modelos:

| Modelo | Para quê | Como |
| :--- | :--- | :--- |
| **Random Forest** (scikit-learn) | Sinais estáticos, feitos com uma pose parada da mão | Classifica um único quadro a partir das coordenadas da mão |
| **LSTM bidirecional** (TensorFlow/Keras) | Sinais com movimento, como "oi" e "boa tarde" | Lê uma sequência de 30 quadros e olha o movimento nos dois sentidos do tempo, com camadas de dropout e parada antecipada para evitar sobreajuste |

A arquitetura sequencial foi pensada para evoluir: dá para trocar por GRU, empilhar camadas ou testar modelos baseados em Transformers sem mudar o resto do sistema.

---

## Pipeline de dados

O SignAI tem um ciclo próprio de dados, do vídeo cru ao modelo em produção:

```mermaid
flowchart LR
    A[Coleta<br/>gravação dos sinais] --> B[Extração<br/>landmarks por quadro]
    B --> C[Dataset<br/>sequências organizadas]
    C --> D[Treino<br/>Random Forest e LSTM]
    D --> E[Avaliação<br/>acurácia e relatório por classe]
    E --> F[Inferência<br/>API em tempo real]
```

- **Coleta:** a própria ferramenta grava exemplos de cada sinal pela webcam, já organizados por classe.
- **Padronização:** as mãos são ordenadas da esquerda para a direita, e quando só uma mão aparece o vetor é completado com zeros, para que todos os exemplos tenham o mesmo formato.
- **Treino e avaliação:** os dados são divididos entre treino e teste, e cada treino gera um relatório de acurácia por classe.
- **Versionamento:** dataset e modelos são salvos em arquivos separados, prontos para um fluxo de CI/CD.

---

## Arquitetura

```mermaid
flowchart TB
    U[Navegador] --> FE[Interface web<br/>HTML, CSS e JavaScript]
    FE --> API[API FastAPI]
    API --> AUTH[Cadastro, login e perfil<br/>JWT + hash de senha]
    API --> REC[Reconhecimento<br/>recebe quadros ou vídeo]
    REC --> MP[MediaPipe + OpenCV]
    MP --> ML[Modelos treinados<br/>Random Forest e LSTM]
    AUTH --> DB[(PostgreSQL)]
    FE --> AV[Avatar de Libras<br/>texto para sinais]
```

| Camada | Tecnologia |
| :--- | :--- |
| Visão computacional | OpenCV, MediaPipe Hands |
| Aprendizado de máquina | TensorFlow/Keras (LSTM bidirecional), scikit-learn (Random Forest), NumPy |
| Backend | Python, FastAPI, SQLAlchemy, Pydantic, Uvicorn |
| Autenticação | JWT, senhas com hash (Argon2 e Passlib) |
| Banco de dados | PostgreSQL |
| Interface | HTML, CSS e JavaScript, com componentes reaproveitados entre páginas |
| Texto para sinais | Widget de avatar em Libras integrado à página |

---

## Decisões técnicas

| Decisão | Alternativa considerada | Por que escolhemos |
| :--- | :--- | :--- |
| **Pontos da mão em vez da imagem** | Rede convolucional sobre o vídeo inteiro | Muito menos dados para treinar, processamento leve e menos sensível a fundo, roupa e iluminação. |
| **Dois modelos** | Um único modelo para tudo | Sinais parados e sinais com movimento têm naturezas diferentes. Um classificador simples resolve os estáticos, e a LSTM cuida dos dinâmicos. |
| **LSTM bidirecional** | LSTM comum | O sentido de um sinal depende do começo e do fim do movimento. Ler a sequência nos dois sentidos ajuda a separar sinais parecidos. |
| **FastAPI** | Flask ou Django | Rápido, assíncrono e com validação automática, bom para servir modelos e receber quadros em sequência. |

---

## Estado atual e próximos passos

| Status | Item |
| :---: | :--- |
| ✅ | Protótipo local com reconhecimento pela webcam e por vídeo enviado |
| ✅ | Pipeline completo de coleta, dataset, treino, avaliação e inferência |
| ✅ | Aplicação web com cadastro, login, perfil, recuperação de senha, captura de sinais e texto para sinais |
| 🔄 | Padronização das coordenadas para as duas mãos e normalização por mão |
| 🔄 | Ampliação do vocabulário de sinais |
| 🔜 | Saída em áudio, para a pessoa ouvinte escutar o que foi sinalizado |
| 🔜 | Histórico de conversas |
| 🔜 | Publicação online e testes com usuários surdos |

---

## Contexto

Projeto Integrador do curso de Ciência da Computação do UniCEUB (Brasília/DF), desenvolvido em equipe, com foco em acessibilidade, inclusão e impacto social.

<div align="center">

<img src="assets/mascote.png" alt="Mascote do SignAI" width="160" />

Feito por [Eduardo Eurico](https://github.com/EduardoEurico) e equipe SignAI

</div>
