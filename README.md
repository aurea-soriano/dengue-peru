# Dengue en el Perú

Panel independiente basado en la sala semanal del CDC Perú. El enlace al informe aparece al pie del panel. El HTML incluye los datos y funciona por sí solo. GitHub Actions consulta los informes cada seis horas y publica mediante GitHub Pages.

## Publicar desde Linux

1. Crea un repositorio público vacío llamado dengue-peru en https://github.com/new sin README, licencia ni .gitignore.
2. Desde la carpeta donde descargaste el ZIP, ejecuta los comandos siguientes. Sustituye TU_USUARIO por tu usuario de GitHub. Necesitas Git autenticado con permiso para subir workflows.

```bash
unzip dengue-peru.zip
cd dengue-peru
git init -b main
git add .
git commit -m "Publicar dashboard de dengue"
git remote add origin https://github.com/TU_USUARIO/dengue-peru.git
git push -u origin main
```

3. En el repositorio, abre Settings → Pages → Build and deployment → Source y elige GitHub Actions.
4. Abre Actions → Dengue Perú → Run workflow. Selecciona main y confirma Run workflow. El primer intento automático podría fallar si Pages todavía estaba desactivado.
5. Cuando deploy aparezca en verde, abre el enlace de ese trabajo o https://TU_USUARIO.github.io/dengue-peru/.

Si subes archivos con el navegador, descomprime primero. Sube index.html, generar.py, requirements.txt y README.md a la raíz. Para incluir la carpeta oculta, usa Add file → Create new file, escribe .github/workflows/pages.yml y copia el contenido del archivo del mismo nombre incluido en el ZIP. En Linux, Ctrl+H muestra los archivos ocultos. Guarda en main.

## Operación

El trabajo se ejecuta en cada push a main, al iniciarlo manualmente y a los 23 minutos de las 00, 06, 12 y 18 UTC. Puede haber retrasos. En repositorios públicos sin actividad durante 60 días, GitHub puede desactivar la programación. Reactívala en Actions. El trabajo de construcción requiere permiso de escritura sobre main para guardar el HTML cuando cambian los datos. La publicación solo incluye index.html.

Si el CDC cambia sus tablas o no responde, revisa las advertencias de Actions. El generador conserva el último corte validado y mantiene visible su semana epidemiológica. Recarga la página para ver una publicación nueva. Para regenerar localmente usa Python 3.12 con python -m pip install -r requirements.txt y luego python generar.py.

Documentación de GitHub en https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages
