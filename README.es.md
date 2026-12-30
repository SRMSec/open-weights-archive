# open-weights-archive

Guarda una copia sin conexión de modelos de pesos abiertos y del software para ejecutarlos, a la medida del disco que tengas.

[Read in English](README.md)

Los modelos abiertos se retiran, cambian de licencia o dejan de estar disponibles en algunos sitios. Una copia en tu disco sigue funcionando. Dices cuánto espacio puedes dedicar y este script propone una colección, la descarga, la comprueba y deja una carpeta que se puede usar sin internet.

```
  #  Para qué              Modelo                  Descarga   Memoria     Calidad  Licencia
  1  Equipos de 8 GB       Qwen3.5-9B                6.3 GB    6.3 GB       autor  apache-2.0
  2  Buscar en documentos  embeddinggemma-2          1.2 GB    1.2 GB           -  apache-2.0
  4  Equipos de 32 GB      Qwen4-35B-A3B            36.1 GB   24.6 GB 1564 código  apache-2.0
  9  Equipos de 256 GB     GLM-5.3-Flash           200.8 GB  200.8 GB        1475  mit
 12  Equipos de 32 GB      Muse-Glimmer-1.5-30B     25.6 GB   25.6 GB        1450  apache-2.0
```

*Parte de la propuesta para 1 TB en un equipo con 32 GB de memoria, 30 de diciembre de 2026.*

## Uso

Necesitas Python 3.9 o posterior. No hay que instalar nada más. Descarga `openweights.py` y ejecuta:

```
python3 openweights.py
```

En Windows, usa `py openweights.py`. El menú sale en español o en inglés según tu sistema. Elige *Crear mi archivo*, di dónde y cuánto espacio, y quita de la propuesta lo que no quieras. Si se corta una descarga, vuelve a abrir el script y elige *Reanudar*.

![Preguntas que hace el script antes de proponer una colección](docs/setup.es.svg)

![Colección propuesta de modelos y software](docs/plan.es.svg)

## Qué obtienes

Una carpeta, o un disco externo, que se explica sola:

| | |
|---|---|
| `START-HERE.html` | qué tienes y cómo usarlo, con o sin Python |
| `models/` | los modelos, con sus licencias y fichas |
| `software/` | los programas para ejecutarlos, para los ordenadores que elijas |
| `SHA256SUMS` | sumas de comprobación, que leen las herramientas habituales |
| `openweights.py` | este script, para que la carpeta no dependa de esta página |

## Software

Tú eliges cuánto guardar:

- **Todo**, como copia de seguridad, con alternativas de cada tipo.
- **Solo lo que necesitan tus modelos**, con alguna alternativa. Es lo que viene por defecto.
- **Nada.**

| | |
|---|---|
| Ejecutar modelos | llama.cpp (también con CUDA), llamafile, Ollama, KoboldCpp, vLLM, MLX LM |
| Chat de escritorio | Jan, LM Studio |
| Tus documentos | AnythingLLM |
| Agentes de código | Pi, OpenCode |
| Controladores | NVIDIA, Visual C++ Runtime |

Guarda el software para tu tipo de ordenador, o para Windows, macOS y Linux. vLLM y MLX se guardan con Python y todos los paquetes que necesitan, y solo si guardas también los pesos originales, que son los que usan. `START-HERE.html` explica cómo instalar y conectar cada programa sin internet.

Las apps que sabemos que descargan su motor al abrirlas por primera vez se quedan fuera, porque no funcionarían desde el archivo. Un archivo nuevo dedica al software como mucho una cuarta parte del espacio; conservar la versión anterior de cada app puede ocupar más.

## Actualización automática

*Actualización automática* añade una tarea semanal a tu sistema (launchd, systemd o el Programador de tareas), sin permisos de administrador. Termina las descargas pendientes, avisa de los modelos retirados y trae modelos nuevos y versiones nuevas del software. Un aviso del sistema te dice si se retira un modelo o falla una actualización, y el menú muestra cómo fue la última vez.

- **Software:** se añade la versión nueva y la anterior se queda si cabe. Las más antiguas se borran.
- **Modelos:** se añaden nuevos mientras haya espacio. Cuando se llena, tú eliges: conservarlo todo, o sustituir los modelos superados por otros más nuevos del mismo grupo de tamaño. Un modelo solo se borra cuando el nuevo está completo y comprobado, así que los dos deben caber un tiempo en el disco, y solo si cualquiera puede descargarlo todavía. Los fijados y los añadidos a mano nunca se sustituyen.
- **Lo que dejas fuera** de una propuesta, o borras, no se vuelve a proponer hasta que lo añadas a mano o lo fijes.

![Menú de un archivo ya creado](docs/menu.es.svg)

## Cómo mantenerlo a salvo

- **Pruébalo.** *Comprobar mi archivo* puede arrancar un modelo usando solo lo que hay en la carpeta y preguntarle algo. Es mejor descubrir un problema mientras todavía puedes descargar.
- **Haz una segunda copia.** *Segunda copia* copia el archivo a otro disco. Si más adelante se daña un fichero, se puede recuperar desde ahí aunque ya no esté en internet.
- **Actualízalo.** *Actualizar mi archivo* te dice cuáles de tus modelos se han retirado de Hugging Face y propone otros nuevos. No borra modelos salvo que actives `renew`, ni busca versiones nuevas de los modelos que ya guardas. Si añades otra vez uno y sus ficheros han cambiado, se conservan las dos versiones.

Usa un disco en formato exFAT, NTFS, APFS o ext4. FAT32 no admite ficheros de más de 4 GB, y el script se detiene antes de descargar si detecta uno.

## Cómo elige

No hay una lista fija. Pide a Hugging Face los modelos GGUF de unos pocos publicadores conocidos y reparte el espacio entre tamaños de equipo (de 8 a 512 GB de memoria), empezando por el tuyo, más modelos para programar, buscar en documentos y transcribir voz. Dentro de cada grupo favorece la variedad entre los laboratorios que los crean, y ordena los modelos por:

1. **Calidad.** Primero, los votos de [Arena](https://arena.ai/leaderboard), donde la gente compara dos respuestas sin saber qué modelo las escribió. Después, con menos peso, los benchmarks publicados en Hugging Face (GPQA, HLE, MMLU-Pro, IFBench, SWE-bench, Terminal-Bench y DeepSWE). La mayoría los publica el autor del modelo y nadie los ha verificado.
2. **Popularidad y fecha.** Las descargas recientes deciden entre modelos de calidad parecida, o cuando no hay datos. Los modelos con pocas descargas quedan fuera.

La propuesta indica de dónde sale la calidad de cada modelo. Arena apenas incluye modelos pequeños, así que para equipos con poca memoria depende de lo que publican los autores. Las notas son de los modelos originales; las versiones comprimidas que se guardan aquí pierden un poco. Para elegir solo por popularidad, cambia `prefer` a `popularity`.

También guarda modelos demasiado grandes para tu equipo, si caben en el disco, porque quizá más adelante tengas uno mejor. Si prefieres solo lo que mueve tu equipo, o modelos para programar, elígelo al crear el archivo. Hay pocos modelos específicos para código y la mayoría piden 32 GB de memoria o más, así que esa opción añade algunos generales que mueva tu equipo y puede dejar espacio sin usar.

El script no prueba los modelos por su cuenta. Los modelos para buscar en documentos y transcribir voz se eligen por popularidad. Puedes dejar fuera cualquiera, fijar los que quieras o añadir otros a mano.

*Descarga* y *Memoria* pueden ser distintas: algunos modelos recientes incluyen una tabla grande que llama.cpp puede leer del disco.

## Línea de comandos

```
python3 openweights.py create 500GB --dry-run     # solo muestra la propuesta
python3 openweights.py create 500GB --folder /ruta/al/disco
python3 openweights.py create 2TB --software all --systems all
python3 openweights.py auto on                    # actualizar cada semana
python3 openweights.py update --yes               # sirve para una tarea programada
python3 openweights.py verify
python3 openweights.py test
python3 openweights.py run qwen
python3 openweights.py copy /ruta/al/segundo/disco
python3 openweights.py restore /ruta/al/segundo/disco
python3 openweights.py get unsloth/Qwen3.8-27B-GGUF --version UD-Q4_K_XL
python3 openweights.py list --memory 16           # qué cabe en 16 GB de memoria
```

La carpeta que indicas en `create` se recuerda. `--help` muestra el resto.

## Ajustes

Se cambian en el menú o con `config CLAVE VALOR`:

| Clave | Por defecto | |
|---|---|---|
| `folder` | `~/open-weights-archive` | dónde está el archivo |
| `language` | `auto` | `auto`, `en`, `es` |
| `memory_gb` | `0` | `0` la detecta (la de vídeo, con una tarjeta NVIDIA) |
| `focus` | `varied` | `varied` (equipos de todos los tamaños), `mine` (solo lo que mueve este), `code` (para programar) |
| `prefer` | `quality` | `quality` (Arena y benchmarks) o `popularity` (popularidad) |
| `quality` | `balanced` | `compact`, `balanced`, `high` |
| `results` | `8` | modelos por lista |
| `speed_limit` | `0` | MB por segundo al descargar; `0` es sin límite |
| `notify` | `yes` | avisos del sistema de la actualización automática |
| `keep_free_gb` | `20` | espacio de disco que no usará |
| `vision` | `yes` | incluye el módulo de imágenes, si lo hay |
| `max_age_months` | `12` | oculta modelos de chat más antiguos |
| `publishers` | `unsloth, ggml-org, lmstudio-community` | por orden de preferencia |
| `pinned` | | repositorios que siempre se incluyen |
| `software` | `needed` | `all` (todo), `needed` (lo necesario), `none` (nada) |
| `renew` | `no` | sustituye modelos superados al actualizar |
| `systems` | `this` | sistemas para los que guardar aplicaciones: `this`, `all` o nombres como `windows-x64` |
| `originals` | `no` | guarda también los pesos originales, para convertir o ajustar |
| `exclude` | `uncensored, abliterated, heretic, medical` | oculta modelos con estas palabras en el nombre o las etiquetas |

Para repositorios que piden permiso, acepta sus condiciones en Hugging Face y define `HF_TOKEN`. Con `GITHUB_TOKEN`, GitHub permite más peticiones. Cada token solo se envía a su sitio y no se guarda.

## Límites

- Depende de Hugging Face, GitHub y las páginas que publican cada programa para crear y actualizar el archivo, pero no para usarlo.
- Ficheros GGUF, más los pesos originales si los pides. Sin modelos para generar imágenes o vídeo.
- llama.cpp no publica una versión para Mac con chip Intel. Ahí, usa llamafile o Jan.
- El software del archivo envejecerá respecto a tu sistema operativo. Actualízalo de vez en cuando.
- LM Studio y el controlador de NVIDIA para Windows se publican sin suma de comprobación. El archivo anota la del fichero que recibió.
- Para saber qué paquetes necesitan vLLM y MLX descarga y ejecuta [uv](https://github.com/astral-sh/uv), que se guarda fuera del archivo.
- Sin probar: vLLM y CUDA en una tarjeta NVIDIA real, y abrir las apps de escritorio sin internet.
- No modifiques el mismo archivo desde dos ordenadores a la vez.
- Las sumas de comprobación indican que un fichero es el que se publicó, no que sea seguro ni bueno.
- Cada modelo tiene su licencia, que sigue aplicándose a tu copia. Léela antes de usarlo comercialmente o compartirlo.

Para replicar repositorios completos que elijas tú, mira [model-mirror](https://github.com/xlr8harder/model-mirror) o la herramienta oficial [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli).

## Colaborar

Se agradecen avisos de errores y propuestas. Para pasar los tests: `python3 -m unittest discover -s tests`.

[Licencia MIT](LICENSE). Sin relación con Hugging Face ni con los proyectos mencionados.
