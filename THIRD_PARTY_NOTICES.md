# Third-party notices

## KataGo (https://github.com/lightvector/KataGo)

`src/kata_board.py` re-implements, with Numba, the input-feature code of KataGo's `python/features.py` and `board.py` (v1.15.3); `src/kata_model.py` loads KataGo's python model definition at run time (downloaded by `src/kata_setup.py`, not redistributed here). KataGo's license (from https://github.com/lightvector/KataGo/blob/v1.15.3/LICENSE):

```
The code in this repository currently relies on several other libraries, parts of libraries,
or external files: clblast, filesystem-1.5.8, half-2.1.0, httplib, mozilla-cacerts,
nlohmann_json, sgfmill, and tclap-1.2.2. For the licenses for those libraries and/or files, see the
individual readmes and/or license files for each one within their respective subdirectories within
cpp/external. Additionally, cpp/core/sha2.cpp derives from another piece of external code
and embeds its own license within that file.

Aside from the above, the license for all OTHER content in this repo is as follows:

----------------------------------------

Copyright 2019 David J Wu ("lightvector") and/or other authors of the content in this repository.
(See 'CONTRIBUTORS' file for a list of authors as well as other indirect contributors).

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

----------------------------------------

Additional disclaimer from David J Wu ("lightvector") regarding the above license and KataGo's
repository (https://github.com/lightvector/KataGo):
I am providing code in the repository to you under an open source license. Because this is my
personal repository, the license you receive to my code is from me, and not my employer (Facebook).```

## KataGo network b18c384nbt-humanv0 and the fine-tuned weights in this repository's release

The base network is downloaded at run time from the KataGo v1.15.0 release (https://github.com/lightvector/KataGo/releases/tag/v1.15.0) and is not redistributed in this repository.

The four fine-tuned backbones attached to this repository's GitHub release v1.0 (`k02.pt`, `k03.pt`, `k04.pt`, `k06.pt`) are modified copies of b18c384nbt-humanv0 (fine-tuned on the AI CUP 2026 training set, with added rank heads). They are distributed under the KataGo Neural Network License (https://katagotraining.org/network_license/), whose copyright and permission notice is reproduced below as the license requires:

```
Copyright 2026 David J Wu ("lightvector").

Permission is hereby granted, free of charge, to any person obtaining a copy of the neural net files or training weight files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
