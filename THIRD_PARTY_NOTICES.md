# Сторонние компоненты AXI Studio

Для кода, тестов и документации AXI Studio можно выбрать [GNU GPL версии 3](LICENSE) или любую более позднюю версию этой лицензии (`GPL-3.0-or-later`). Каждый сторонний компонент сохраняет свои условия, включая права на его отдельное использование и изменение.

В репозитории опубликованы исходники приложения. Пакеты устанавливаются отдельно. Ниже приведены версии из проверенной среды Windows x64, CPython 3.12.16. Для шести прямых зависимостей версии закреплены в [requirements.txt](requirements.txt). Косвенные зависимости и содержимое бинарных пакетов могут отличаться при другой установке.

## Прямые зависимости

| Проект и исходники | Проверенная версия | Назначение | Условия |
| --- | --- | --- | --- |
| [Gerbonara](https://gitlab.com/gerbolyze/gerbonara) | [1.6.3](https://pypi.org/project/gerbonara/1.6.3/) | Примитивы Gerber и контуры маски | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [Shapely](https://github.com/shapely/shapely) | [2.2.0](https://pypi.org/project/shapely/2.2.0/) | Геометрия площадок, пересечения и пространственный поиск | [BSD-3-Clause](https://github.com/shapely/shapely/blob/main/LICENSE.txt), отдельно GEOS |
| [NumPy](https://github.com/numpy/numpy) | [2.5.5](https://pypi.org/project/numpy/2.5.5/) | Массивы пикселей и матрицы преобразований | [BSD-3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt), 0BSD, MIT, Zlib, CC0-1.0 и уведомления сборки |
| [Pillow](https://github.com/python-pillow/Pillow) | [13.0.0](https://pypi.org/project/pillow/13.0.0/) | Чтение снимков, преобразования и вывод в Tk | [MIT-CMU](https://github.com/python-pillow/Pillow/blob/main/LICENSE) и лицензии кодеков |
| [opencv-python-headless](https://github.com/opencv/opencv-python) | [4.14.0.94](https://pypi.org/project/opencv-python-headless/4.14.0.94/) | Совмещение, фильтрация и сегментация | [Скрипты сборки MIT](https://github.com/opencv/opencv-python/blob/4.x/LICENSE.txt), [OpenCV Apache-2.0](https://github.com/opencv/opencv/blob/4.x/LICENSE) |
| [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) | [5.13.0](https://pypi.org/project/pypdfium2/5.13.0/) | Поиск текста и отрисовка схем PDF | [Apache-2.0 или BSD-3-Clause](https://github.com/pypdfium2-team/pypdfium2#licensing), отдельно PDFium |

## Что входит в пакеты Windows

- **Shapely** поставляется с [GEOS](https://github.com/libgeos/geos) 3.14.1 под [LGPL-2.1](https://spdx.org/licenses/LGPL-2.1-only.html). Уведомления находятся в `LICENSE_GEOS` и `LICENSE_win32`. Последний файл относится к среде выполнения Microsoft Visual C++.
- **OpenCV** содержит отдельный модуль [FFmpeg](https://ffmpeg.org/legal.html). Авторы [opencv-python](https://github.com/opencv/opencv-python#licensing) указывают для него LGPL-2.1. В этой версии приложения обрабатываются только снимки. [Сценарий сборки](AXI-Studio.spec) исключает DLL `opencv_videoio_ffmpeg*`. Остальные уведомления см. в `LICENSE-3RD-PARTY.txt` установленного пакета.
- **pypdfium2** включает [PDFium](https://pdfium.googlesource.com/pdfium/) 153.0.7999.0 под [лицензией семейства BSD](https://pdfium.googlesource.com/pdfium/+/main/LICENSE). При передаче бинарной сборки PDFium сохраняйте полный каталог `BUILD_LICENSES` соответствующей платформы. Он содержит в том числе условия FreeType, ICU, libjpeg-turbo, libpng, libtiff, OpenJPEG и zlib.
- **NumPy** в этой среде содержит уведомления [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) (BSD-3-Clause), [LAPACK](https://github.com/Reference-LAPACK/lapack) (BSD-3-Clause-Open-MPI) и [GCC Runtime Library](https://www.gnu.org/licenses/gcc-exception-3.1.html) (GPL-3.0-or-later WITH GCC-exception-3.1). Полный набор находится в каталоге `licenses` установленной версии.
- **Pillow** перечисляет дополнительные библиотеки и условия поставки в собственном файле `LICENSE`. Сохраняйте его целиком.
- **Gerbonara** указывает Apache-2.0 для библиотеки. В файлах парсера указаны Hamilton Kibbe, Hiroshi Murayama и Jan Sebastian Götte. Пакет также содержит необязательный файл `gerbonara/data/newstroke_font.cpp` из [KiCad](https://gitlab.com/kicad/code/kicad) с заголовком GPL-2.0-or-later и уведомлениями MIT и OFL-1.1. AXI Studio не использует этот шрифт. Модуль `gerbonara.newstroke` исключён из сборки.
- **Rtree** в проверенной среде использует [libspatialindex](https://github.com/libspatialindex/libspatialindex) 2.1.0 под [MIT](https://github.com/libspatialindex/libspatialindex/blob/main/COPYING).

## Косвенные зависимости

Эти пакеты устанавливаются по зависимостям Gerbonara. Само приложение не запускает веб-сервер. Наличие пакета в окружении не означает, что он попадает в EXE.

| Через какой пакет | Установленные проекты | Лицензия |
| --- | --- | --- |
| Gerbonara | [Click](https://github.com/pallets/click) 8.5.1 | BSD-3-Clause |
| Gerbonara | [Rtree](https://github.com/Toblerity/rtree) 1.4.1, [Quart](https://github.com/pallets/quart) 0.22.0 | MIT |
| Quart | [aiofiles](https://github.com/Tinche/aiofiles) 25.1.0 | Apache-2.0 |
| Quart | [Blinker](https://github.com/pallets-eco/blinker) 1.9.0, [Hypercorn](https://github.com/pgjones/hypercorn) 0.18.0 | MIT |
| Quart и Flask | [Flask](https://github.com/pallets/flask) 3.1.3, [ItsDangerous](https://github.com/pallets/itsdangerous) 2.2.0, [Jinja2](https://github.com/pallets/jinja) 3.1.6, [MarkupSafe](https://github.com/pallets/markupsafe) 3.0.4, [Werkzeug](https://github.com/pallets/werkzeug) 3.1.9 | BSD-3-Clause |
| Hypercorn и h2 | [h11](https://github.com/python-hyper/h11) 0.16.0, [h2](https://github.com/python-hyper/h2) 4.4.1, [hpack](https://github.com/python-hyper/hpack) 4.2.0, [hyperframe](https://github.com/python-hyper/hyperframe) 6.1.0, [priority](https://github.com/python-hyper/priority) 2.0.0, [wsproto](https://github.com/python-hyper/wsproto) 1.3.2 | MIT |

## Среда выполнения и сборка

Интерфейс использует [CPython](https://github.com/python/cpython/blob/3.12/LICENSE) (условия PSF и включённых компонентов) и [Tcl/Tk](https://www.tcl-lang.org/software/tcltk/license.html) (Tcl 8.6.15). Для архива проверок используется [SQLite](https://www.sqlite.org/copyright.html) 3.55.0. Авторы передали её код в общественное достояние.

В тестовую сборку Windows также вошли библиотеки [OpenSSL](https://github.com/openssl/openssl) 3.5.10 (Apache-2.0), [libffi](https://github.com/libffi/libffi) (MIT), [zlib](https://github.com/madler/zlib) (Zlib) и [среда выполнения Microsoft Visual C++](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files) с собственными условиями распространения.

| Инструмент | Условия |
| --- | --- |
| [PyInstaller](https://github.com/pyinstaller/pyinstaller) 6.22.3 | GPL-2.0-or-later с [исключением для загрузчика](https://pyinstaller.org/en/stable/license.html), отдельные файлы под Apache-2.0 |
| [pyinstaller-hooks-contrib](https://github.com/pyinstaller/pyinstaller-hooks-contrib/blob/master/LICENSE) 2026.10 | GPL-2.0-or-later, хуки времени исполнения под Apache-2.0 |
| [altgraph](https://github.com/ronaldoussoren/altgraph) 0.17.5, [pefile](https://github.com/erocarrera/pefile) 2024.8.26, [setuptools](https://github.com/pypa/setuptools) 84.2.1 | MIT |
| [packaging](https://github.com/pypa/packaging) 26.4 | Apache-2.0 или BSD-2-Clause |
| [pywin32-ctypes](https://github.com/enthought/pywin32-ctypes) 0.2.3 | BSD-3-Clause |

## К каким компонентам относятся исключения

В соответствии с [разделом 7 GPLv3](LICENSE) дополнительные разрешения для отдельных компонентов не распространяются автоматически на всю программу. Для собственного кода AXI Studio дополнительных исключений нет.

- **Библиотека времени выполнения GCC.** По данным NumPy 2.5.5 для Windows x64, библиотека `libgfortran` статически включена в `numpy.libs/libscipy_openblas*.dll`. Условие `GPL-3.0-or-later WITH GCC-exception-3.1` относится к этой библиотеке времени выполнения. [Исключение GCC 3.1](https://spdx.org/licenses/GCC-exception-3.1.html) разрешает при соблюдении его условий распространять скомпилированный код вместе с независимыми модулями. В проверенной сборке текст исключения и уведомления находятся в `dist/licenses/numpy-2.5.5.dist-info/licenses/LICENSE.txt`.
- **Загрузчик PyInstaller.** [Исключение для загрузчика](https://pyinstaller.org/en/stable/license.html) позволяет включить скомпилированный загрузчик в приложение. При изменении или отдельном распространении самого загрузчика сверяйтесь с [условиями PyInstaller](https://github.com/pyinstaller/pyinstaller/blob/develop/COPYING.txt).

## Перед передачей собранного приложения

1. Сверьте фактический состав сборки с этим списком. Для проверки конкретного пакета выполните `python -m pip show -f ИМЯ_ПАКЕТА`. Версии библиотек и тексты уведомлений в установленном пакете имеют значение.
2. Сценарий сборки копирует в `dist` лицензию проекта, этот документ и доступные файлы лицензий ряда пакетов из `.dist-info`. Дополните комплект применимыми текстами лицензий и уведомлениями для среды Python, Tcl/Tk, Gerbonara, системных библиотек и остальных включённых компонентов. Если компонент поставляется без текста Apache-2.0, приложите [полный текст](https://www.apache.org/licenses/LICENSE-2.0.txt).
3. Для включённых библиотек под LGPL проверьте условия [разделов 4 и 6 LGPL-2.1](https://spdx.org/licenses/LGPL-2.1-only.html). Учтите предоставление соответствующих исходников, возможность заменить или перелинковать библиотеку и отлаживать её изменения. Сборка в один EXE сама по себе этого не гарантирует.
4. При распространении EXE по [GPLv3](LICENSE) передайте её текст и выполните требования раздела 6 о предоставлении соответствующего исходного кода. Например, на странице загрузки рядом с EXE разместите ссылку на полный комплект исходников именно этой сборки, включая необходимые сценарии сборки и установки. Обеспечьте доступ к ним без дополнительной платы. Проверьте условия всех включённых компонентов.
5. Если сборка содержит DLL Microsoft Visual C++, отдельно проверьте [права на их распространение](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files). Исключения GCC и PyInstaller таких прав не предоставляют.
