DOCUMENTAÇÃO DAS TABELAS ESTATÍSTICAS DO RB23
=============================================

Este arquivo descreve o objetivo e o conteúdo das tabelas:

1. master_statistics.csv
2. summary_statistics.csv

As tabelas foram geradas pelo script compute_statistics.py a partir dos arquivos
de comparação entre a trajetória reconstruída por dead reckoning e a trajetória
de referência fornecida pelo OptiTrack.

-------------------------------------------------------------------------------
1. master_statistics.csv
-------------------------------------------------------------------------------

OBJETIVO

A tabela master_statistics.csv reúne, em uma única planilha, as métricas
calculadas individualmente para cada ensaio experimental.

Cada linha corresponde a um experimento, por exemplo:

- trial01_straight
- trial04_square
- trial02_random

A tabela deve ser utilizada para:

- comparar ensaios individuais;
- investigar repetibilidade;
- identificar possíveis outliers;
- verificar diferenças entre trajetórias straight, square e random;
- selecionar as métricas mais relevantes para o artigo;
- produzir tabelas resumidas e figuras consolidadas.

DESCRIÇÃO DAS COLUNAS

IDENTIFICAÇÃO DO EXPERIMENTO
----------------------------

experiment
    Nome completo do ensaio, conforme o prefixo utilizado nos arquivos.
    Exemplo: trial01_straight.

trajectory_type
    Tipo de trajetória executada:
    - straight: movimento predominantemente retilíneo;
    - square: trajetória aproximadamente quadrada;
    - random: movimentos aleatórios com avanços, retornos e giros.

trial_number
    Número da repetição dentro de cada tipo de trajetória.
    Exemplo: trial03_straight possui trial_number igual a 3.

analysis_status
    Campo reservado para indicar a condição do ensaio na análise.
    O valor inicial é "included".
    Pode ser alterado futuramente, por exemplo, para:
    - included;
    - review;
    - excluded;
    - anomalous.

notes
    Campo textual reservado para observações sobre o ensaio.
    Pode registrar, por exemplo, execução anômala, problemas de teleoperação,
    perda de dados ou justificativas para tratamento separado.

CARACTERÍSTICAS TEMPORAIS E DO PERCURSO
---------------------------------------

sample_count
    Número de amostras utilizadas na comparação entre dead reckoning e
    OptiTrack após a sincronização temporal.

duration_sec
    Duração do intervalo analisado, em segundos.

mean_sampling_frequency_hz
    Frequência média das amostras utilizadas na comparação, em hertz.

cumulative_path_length_m
    Distância total estimada como percorrida pelo centro do robô, em metros.
    É calculada pela soma dos módulos dos deslocamentos incrementais do
    dead reckoning. Diferentemente do deslocamento líquido, sempre aumenta
    enquanto o robô se move, mesmo que ele retorne ao ponto inicial.

net_displacement_m
    Distância em linha reta entre a posição inicial e a posição final estimada
    pelo dead reckoning, em metros.

mean_speed_m_s
    Velocidade média ao longo do ensaio, em metros por segundo.
    É calculada por:
        cumulative_path_length_m / duration_sec

MÉTRICAS DO ERRO DE POSIÇÃO
---------------------------

mae_position_m
    Mean Absolute Error de posição, em metros.
    Representa a média aritmética das distâncias entre a posição estimada
    pelo dead reckoning e a posição medida pelo OptiTrack.

rmse_position_m
    Root Mean Square Error de posição, em metros.
    É a raiz quadrada da média dos erros de posição elevados ao quadrado.
    Penaliza mais fortemente os erros elevados do que o MAE.

median_position_error_m
    Mediana do erro de posição, em metros.
    Metade das amostras apresenta erro abaixo desse valor e metade acima.
    É menos sensível a valores extremos do que a média.

std_position_error_m
    Desvio padrão amostral do erro de posição, em metros.
    Indica a dispersão dos erros ao redor de sua média.

p90_position_error_m
    Percentil 90 do erro de posição, em metros.
    Em 90% das amostras, o erro foi menor ou igual a esse valor.

p95_position_error_m
    Percentil 95 do erro de posição, em metros.
    Em 95% das amostras, o erro foi menor ou igual a esse valor.

max_position_error_m
    Maior erro de posição observado durante o ensaio, em metros.
    Representa o pior caso registrado.

final_position_error_m
    Erro de posição no último instante analisado, em metros.
    É uma medida importante da deriva acumulada ao final do percurso.

ERROS NAS COMPONENTES X E Y
---------------------------

mean_error_x_m
    Média aritmética do erro assinado na coordenada X, em metros.
    Valores positivos e negativos preservam o sentido do desvio.

mean_error_y_m
    Média aritmética do erro assinado na coordenada Y, em metros.

rmse_error_x_m
    RMSE da componente X do erro, em metros.

rmse_error_y_m
    RMSE da componente Y do erro, em metros.

final_error_x_m
    Erro assinado na coordenada X no último instante analisado, em metros.

final_error_y_m
    Erro assinado na coordenada Y no último instante analisado, em metros.

MÉTRICAS DO ERRO DE ORIENTAÇÃO EM RADIANOS
------------------------------------------

mae_heading_rad
    MAE do erro de orientação, em radianos.
    Representa a média dos módulos das diferenças angulares entre
    dead reckoning e OptiTrack.

rmse_heading_rad
    RMSE do erro de orientação, em radianos.
    Penaliza mais fortemente grandes diferenças angulares.

median_heading_error_rad
    Mediana do módulo do erro de orientação, em radianos.

std_heading_error_rad
    Desvio padrão amostral do módulo do erro de orientação, em radianos.

p95_heading_error_rad
    Percentil 95 do módulo do erro de orientação, em radianos.

max_heading_error_rad
    Maior módulo do erro de orientação observado, em radianos.

final_heading_error_rad
    Erro angular assinado no último instante analisado, em radianos.
    O sinal indica o sentido da diferença entre as orientações.

final_absolute_heading_error_rad
    Módulo do erro angular final, em radianos.
    Informa apenas a magnitude do erro, independentemente do sentido.

MÉTRICAS DO ERRO DE ORIENTAÇÃO EM GRAUS
---------------------------------------

mae_heading_deg
    MAE do erro de orientação convertido para graus.

rmse_heading_deg
    RMSE do erro de orientação convertido para graus.

max_heading_error_deg
    Maior módulo do erro de orientação convertido para graus.

final_heading_error_deg
    Erro angular final assinado, convertido para graus.

final_absolute_heading_error_deg
    Módulo do erro angular final, convertido para graus.

MÉTRICAS NORMALIZADAS PELA DISTÂNCIA
------------------------------------

mae_position_per_meter
    MAE de posição dividido pela distância total percorrida.
    Unidade: metro de erro por metro percorrido (m/m).

rmse_position_per_meter
    RMSE de posição dividido pela distância total percorrida.
    Unidade: m/m.

max_position_error_per_meter
    Erro máximo de posição dividido pela distância total percorrida.
    Unidade: m/m.

final_position_error_per_meter
    Erro final de posição dividido pela distância total percorrida.
    Unidade: m/m.
    Pode ser interpretado como deriva final normalizada pela distância.

rmse_position_percent
    RMSE de posição normalizado pela distância e expresso em porcentagem:
        100 × rmse_position_per_meter

final_position_error_percent
    Erro final de posição normalizado pela distância e expresso em porcentagem:
        100 × final_position_error_per_meter

MÉTRICAS NORMALIZADAS PELO TEMPO
--------------------------------

rmse_position_per_second
    RMSE de posição dividido pela duração do ensaio.
    Unidade: metro de erro por segundo de ensaio (m/s).
    Não representa velocidade física do robô; é apenas uma taxa normalizada
    de erro em relação ao tempo.

final_position_error_per_second
    Erro final de posição dividido pela duração do ensaio.
    Unidade: m/s.
    Deve ser interpretado como taxa média de acúmulo do erro final.

MÉTRICAS ANGULARES NORMALIZADAS PELA DISTÂNCIA
----------------------------------------------

rmse_heading_per_meter_rad_m
    RMSE angular dividido pela distância total percorrida.
    Unidade: radiano de erro por metro percorrido (rad/m).

final_heading_error_per_meter_rad_m
    Módulo do erro angular final dividido pela distância total percorrida.
    Unidade: rad/m.

-------------------------------------------------------------------------------
2. summary_statistics.csv
-------------------------------------------------------------------------------

OBJETIVO

A tabela summary_statistics.csv apresenta estatísticas agregadas por tipo de
trajetória.

Cada linha corresponde a um grupo:

- straight;
- square;
- random.

Ela permite comparar o comportamento médio e a variabilidade dos diferentes
padrões de movimento, sem precisar examinar individualmente todos os ensaios.

A tabela foi calculada usando todos os ensaios presentes na tabela mestre.
Nenhum ensaio foi excluído automaticamente.

COLUNAS DE IDENTIFICAÇÃO
------------------------

trajectory_type
    Tipo de trajetória do grupo: straight, square ou random.

trial_count
    Número de ensaios incluídos naquele grupo.

CONVENÇÃO DAS DEMAIS COLUNAS
----------------------------

As demais colunas seguem o padrão:

    <nome_da_métrica>_<estatística>

Exemplo:

    rmse_position_m_mean
    rmse_position_m_std
    rmse_position_m_min
    rmse_position_m_max

A parte <nome_da_métrica> corresponde a uma métrica descrita na seção da
master_statistics.csv.

Os sufixos possuem os seguintes significados:

_mean
    Média aritmética da métrica entre os ensaios daquele tipo de trajetória.

_std
    Desvio padrão amostral da métrica entre os ensaios daquele tipo.
    Indica a variabilidade entre as repetições.

_min
    Menor valor da métrica observado entre os ensaios do grupo.

_max
    Maior valor da métrica observado entre os ensaios do grupo.

MÉTRICAS AGREGADAS PRESENTES
----------------------------

A summary_statistics.csv agrega as seguintes métricas da tabela mestre:

duration_sec
    Duração dos ensaios.

cumulative_path_length_m
    Distância total percorrida.

mean_speed_m_s
    Velocidade média.

mae_position_m
    MAE de posição.

rmse_position_m
    RMSE de posição.

max_position_error_m
    Erro máximo de posição.

final_position_error_m
    Erro final de posição.

p95_position_error_m
    Percentil 95 do erro de posição.

mae_heading_rad
    MAE angular em radianos.

rmse_heading_rad
    RMSE angular em radianos.

max_heading_error_rad
    Erro angular máximo em radianos.

final_absolute_heading_error_rad
    Módulo do erro angular final em radianos.

mae_heading_deg
    MAE angular em graus.

rmse_heading_deg
    RMSE angular em graus.

max_heading_error_deg
    Erro angular máximo em graus.

final_absolute_heading_error_deg
    Módulo do erro angular final em graus.

mae_position_per_meter
    MAE de posição normalizado pela distância.

rmse_position_per_meter
    RMSE de posição normalizado pela distância.

final_position_error_per_meter
    Erro final de posição normalizado pela distância.

rmse_position_percent
    RMSE de posição normalizado pela distância, em porcentagem.

final_position_error_percent
    Erro final de posição normalizado pela distância, em porcentagem.

-------------------------------------------------------------------------------
OBSERVAÇÕES IMPORTANTES
-------------------------------------------------------------------------------

1. A tabela mestre deve ser considerada a fonte primária para a análise dos
   ensaios individuais.

2. A tabela resumida depende diretamente dos ensaios incluídos na tabela
   mestre. Caso um ensaio seja removido ou classificado separadamente, a tabela
   resumida deve ser regenerada.

3. Métricas normalizadas pela distância facilitam a comparação entre ensaios
   com comprimentos diferentes, mas não substituem as métricas absolutas.

4. MAE e RMSE são complementares:
   - MAE representa o erro médio de forma intuitiva;
   - RMSE atribui maior peso aos erros elevados.

5. O erro final mede apenas o último instante. Ele não descreve sozinho o
   comportamento do erro durante todo o experimento.

6. As colunas analysis_status e notes foram incluídas para permitir auditoria
   e decisões futuras sem apagar os dados originais.

7. Antes de utilizar as métricas no artigo, deve-se verificar:
   - redundância entre métricas;
   - sensibilidade a outliers;
   - efeito da distância percorrida;
   - efeito do tipo de trajetória;
   - repetibilidade entre ensaios.
