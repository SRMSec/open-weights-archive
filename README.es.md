# open-weights-archive

Guarda una copia sin conexión de modelos de pesos abiertos y del software para ejecutarlos, a la medida del disco que tengas.

[Read in English](README.md)

Los modelos abiertos se retiran, cambian de licencia o dejan de estar disponibles en algunos sitios. Una copia en tu disco sigue funcionando. Dices cuánto espacio puedes dedicar y este script propone una colección, la descarga, la comprueba y deja una carpeta que se puede usar sin internet.

```
  #  Para qué              Modelo                            Descarga   Memoria  Licencia
  1  Equipos de 8 GB       Qwen3.5-9B                          6.3 GB    6.3 GB  apache-2.0
  2  Buscar en documentos  embeddinggemma-2                    1.2 GB    1.2 GB  apache-2.0
  4  Equipos de 32 GB      Qwen4-35B-A3B                      36.1 GB   24.6 GB  apache-2.0
  9  Equipos de 256 GB     GLM-5.3-Flash                     200.8 GB  200.8 GB  mit
 11  Programar             Laguna-S-2.1                       48.4 GB   48.4 GB  openmdw-1.1
```

*Parte de la propuesta para 1 TB en un equipo con 32 GB de memoria, 30 de diciembre de 2026.*

## Uso

Necesitas Python 3.9 o posterior. No hay que instalar nada más. Descarga `openweights.py` y ejecuta:

```
python3 openweights.py
```

En Windows, usa `py openweights.py`. El menú sale en español o en inglés según tu sistema. Elige *Crear mi archivo*, di dónde y cuánto espacio, y quita de la propuesta lo que no quieras. Si se corta una descarga, vuelve a abrir el script y elige *Reanudar*.

## Qué obtienes

Una carpeta, o un disco externo, que se explica sola:

| | |
|---|---|
| `START-HERE.html` | qué tienes y cómo usarlo, con o sin Python |
| `models/` | los modelos, con sus licencias y fichas |
| `software/` | llama.cpp para Windows, Linux y Mac con chip de Apple, y Jan para tu sistema |
| `SHA256SUMS` | sumas de comprobación, que leen las herramientas habituales |
| `openweights.py` | este script, para que la carpeta no dependa de esta página |

## Cómo mantenerlo a salvo

- **Pruébalo.** *Comprobar mi archivo* puede arrancar un modelo usando solo lo que hay en la carpeta y preguntarle algo. Es mejor descubrir un problema mientras todavía puedes descargar.
- **Haz una segunda copia.** *Segunda copia* copia el archivo a otro disco. Si más adelante se daña un fichero, se puede recuperar desde ahí aunque ya no esté en internet.
- **Actualízalo.** *Actualizar mi archivo* te dice cuáles de tus modelos se han retirado de Hugging Face y propone otros nuevos. No sustituye ni borra lo que tienes, ni busca versiones nuevas de los modelos que ya guardas. Si añades otra vez uno y sus ficheros han cambiado, se conservan las dos versiones.

Usa un disco en formato exFAT, NTFS, APFS o ext4. FAT32 no admite ficheros de más de 4 GB, y el script se detiene antes de descargar si detecta uno.

## Cómo elige

No hay una lista fija. Pide a Hugging Face los modelos GGUF de unos pocos publicadores conocidos y reparte el espacio entre tamaños de equipo (de 8 a 512 GB de memoria), empezando por el tuyo, más modelos para programar, buscar en documentos y transcribir voz. Dentro de cada grupo mira las descargas recientes y la fecha, y favorece la variedad entre los laboratorios que los crean.

También guarda modelos demasiado grandes para tu equipo, si caben en el disco, porque quizá más adelante tengas uno mejor.

Es un filtro por popularidad y tamaño. No prueba lo buenos que son los modelos. Puedes dejar fuera cualquiera, fijar los que quieras o añadir otros a mano.

*Descarga* y *Memoria* pueden ser distintas: algunos modelos recientes incluyen una tabla grande que llama.cpp puede leer del disco.

## Línea de comandos

```
python3 openweights.py create 500GB --dry-run     # solo muestra la propuesta
python3 openweights.py create 500GB --folder /ruta/al/disco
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
| `quality` | `balanced` | `compact`, `balanced`, `high` |
| `results` | `8` | modelos por lista |
| `keep_free_gb` | `20` | espacio de disco que no usará |
| `vision` | `yes` | incluye el módulo de imágenes, si lo hay |
| `max_age_months` | `12` | oculta modelos de chat más antiguos |
| `publishers` | `unsloth, ggml-org, lmstudio-community` | por orden de preferencia |
| `pinned` | | repositorios que siempre se incluyen |
| `systems` | `this` | sistemas para los que guardar aplicaciones: `this`, `all` o nombres como `windows-x64` |
| `apps` | `llamacpp, jan` | también `ollama`, `koboldcpp`, `unsloth`, `anythingllm`, `opencode`, `llamaswap` |
| `originals` | `no` | guarda también los pesos originales, para convertir o ajustar |
| `exclude` | `uncensored, abliterated, heretic, medical` | oculta modelos con estas palabras en el nombre o las etiquetas |

Para repositorios que piden permiso, acepta sus condiciones en Hugging Face y define `HF_TOKEN`. Con `GITHUB_TOKEN`, GitHub permite más peticiones. Cada token solo se envía a su sitio y no se guarda.

## Límites

- Depende de Hugging Face y GitHub para crear y actualizar el archivo, pero no para usarlo.
- Ficheros GGUF, más los pesos originales si los pides. Sin modelos para generar imágenes o vídeo.
- llama.cpp no publica una versión para Mac con chip Intel. Ahí, usa Jan para abrir los modelos.
- El software del archivo envejecerá respecto a tu sistema operativo. Actualízalo de vez en cuando.
- No modifiques el mismo archivo desde dos ordenadores a la vez.
- Las sumas de comprobación indican que un fichero es el que se publicó, no que sea seguro ni bueno.
- Cada modelo tiene su licencia, que sigue aplicándose a tu copia. Léela antes de usarlo comercialmente o compartirlo.

Para replicar repositorios completos que elijas tú, mira [model-mirror](https://github.com/xlr8harder/model-mirror) o la herramienta oficial [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli).

## Colaborar

Se agradecen avisos de errores y propuestas. Para pasar los tests: `python3 -m unittest discover -s tests`.

[Licencia MIT](LICENSE). Sin relación con Hugging Face ni con los proyectos mencionados.
