<div align="center">

# 🧠 SignAI

**Inteligência artificial que reconhece sinais de Libras pela webcam e traduz para texto, em tempo real.**

<img src="assets/mascote.png" alt="Mascote do SignAI" width="220" />

</div>

> 🔒 **Repositório de vitrine.** O código-fonte e os modelos treinados do SignAI são privados, porque o projeto está sendo preparado como produto. Aqui estão a ideia, a arquitetura e o estado atual. Uma demonstração pode ser combinada pelo meu perfil do GitHub.

---

## O problema

A maioria das pessoas ouvintes não sabe Libras, e intérpretes nem sempre estão disponíveis em atendimentos, escolas e serviços. Isso cria uma barreira diária de comunicação para pessoas surdas.

## A proposta

O SignAI usa visão computacional e aprendizado de máquina para reconhecer sinais feitos diante de uma câmera comum e mostrar o significado em texto na hora, sem equipamento especial. A evolução planejada é converter o texto também em áudio, e oferecer o caminho inverso, de texto para sinais.

---

## Como funciona

```mermaid
flowchart LR
    A[Webcam] --> B[OpenCV<br/>captura dos quadros]
    B --> C[MediaPipe Hands<br/>21 pontos por mão]
    C --> D[Vetor de landmarks]
    D --> E{Tipo de sinal}
    E -->|estático| F[Random Forest]
    E -->|com movimento| G[LSTM bidirecional<br/>sequência de 30 quadros]
    F --> H[Texto na tela]
    G --> H
```

1. **Captura:** a webcam é lida quadro a quadro com OpenCV.
2. **Extração de pontos:** o MediaPipe localiza 21 pontos de cada mão. O modelo não usa a imagem em si, só a posição das articulações, o que deixa o processamento leve.
3. **Classificação:**
   - sinais **estáticos** (uma pose da mão) passam por um classificador Random Forest;
   - sinais **com movimento** são tratados como uma sequência de 30 quadros e passam por uma rede **LSTM bidirecional** em TensorFlow/Keras.
4. **Resultado:** o gesto reconhecido aparece sobre o vídeo e pode ser consultado pela API.

### Pipeline de dados próprio

O projeto tem um ciclo completo de **coleta → montagem do dataset → treino → inferência**. Os vídeos de cada sinal são gravados pela própria ferramenta, os landmarks são extraídos e organizados, e os modelos são treinados e versionados a partir disso. Quando só uma mão aparece no quadro, o vetor é completado com zeros para manter o formato.

---

## Arquitetura

```mermaid
flowchart TB
    U[Navegador] --> FE[Interface web<br/>HTML, CSS e JS]
    FE --> API[API FastAPI]
    API --> AUTH[Cadastro, login e perfil<br/>JWT + hash de senha]
    API --> REC[Endpoint de reconhecimento<br/>recebe landmarks e devolve o gesto]
    REC --> ML[Modelos treinados<br/>Random Forest e LSTM]
    AUTH --> DB[(PostgreSQL)]
```

| Camada | Tecnologia |
| :--- | :--- |
| Visão computacional | OpenCV, MediaPipe |
| Aprendizado de máquina | TensorFlow/Keras (LSTM bidirecional), scikit-learn (Random Forest), NumPy |
| Backend | Python, FastAPI, SQLAlchemy, Pydantic |
| Autenticação | JWT, senhas com hash |
| Banco de dados | PostgreSQL |
| Interface | HTML, CSS e JavaScript |

---

## Estado atual

- ✅ Protótipo local funcionando, com reconhecimento de sinais pela webcam em tempo real.
- ✅ Pipeline completo de coleta, dataset, treino e inferência.
- ✅ Aplicação web com cadastro, login, perfil, página de captura de sinais e página de texto para sinais.
- 🔄 Em andamento: padronização das features para as duas mãos, normalização por mão e ampliação do vocabulário de sinais.
- 🔜 Próximos passos: saída em áudio, publicação online e testes com usuários surdos.

---

## Contexto

Projeto Integrador do curso de Ciência da Computação do UniCEUB (Brasília/DF), desenvolvido em equipe, com foco em acessibilidade, inclusão e impacto social.

<div align="center">

Feito por [Eduardo Eurico](https://github.com/EduardoEurico) e equipe SignAI

</div>
