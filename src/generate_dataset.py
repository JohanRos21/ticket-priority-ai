import os
import pandas as pd


DATA_PATH = "data/tickets_dataset.csv"


tickets = [
    # Alta
    {"text": "No puedo iniciar sesión y necesito entregar un reporte urgente", "priority": "alta"},
    {"text": "El sistema no carga y todos los usuarios están afectados", "priority": "alta"},
    {"text": "No me carga nada y los reclamos no paran de llegar", "priority": "alta"},
    {"text": "El módulo de pagos está caído y no se pueden registrar ventas", "priority": "alta"},
    {"text": "El sistema muestra error 500 en producción", "priority": "alta"},
    {"text": "No se pueden generar matrículas y hay padres esperando atención", "priority": "alta"},
    {"text": "Se perdió información importante después de actualizar el sistema", "priority": "alta"},
    {"text": "La aplicación se cierra al registrar pagos importantes", "priority": "alta"},
    {"text": "Todos los usuarios fueron desconectados inesperadamente", "priority": "alta"},
    {"text": "El servidor principal no responde desde hace una hora", "priority": "alta"},
    {"text": "No se puede acceder al sistema administrativo", "priority": "alta"},
    {"text": "El sistema bloquea el ingreso de usuarios activos", "priority": "alta"},
    {"text": "No puedo registrar ventas y el negocio está detenido", "priority": "alta"},
    {"text": "El sistema eliminó datos de clientes por error", "priority": "alta"},
    {"text": "La base de datos no responde y el sistema está detenido", "priority": "alta"},
    {"text": "No funciona el login y nadie puede entrar a la plataforma", "priority": "alta"},
    {"text": "Error crítico al guardar información de estudiantes", "priority": "alta"},
    {"text": "El sistema de pagos rechaza todas las operaciones", "priority": "alta"},
    {"text": "No se pueden emitir comprobantes y hay atención detenida", "priority": "alta"},
    {"text": "La tienda virtual no procesa compras desde la mañana", "priority": "alta"},
    {"text": "El sistema se cayó durante una operación importante", "priority": "alta"},
    {"text": "Los usuarios reportan pérdida de información sensible", "priority": "alta"},
    {"text": "No carga el panel principal y afecta a toda la institución", "priority": "alta"},
    {"text": "Los padres no pueden completar la matrícula en línea", "priority": "alta"},
    {"text": "El sistema no permite registrar nuevos alumnos", "priority": "alta"},
    {"text": "El módulo de inventario dejó de funcionar completamente", "priority": "alta"},
    {"text": "Hay error general en producción y nadie puede usar el sistema", "priority": "alta"},
    {"text": "El sistema devuelve error al intentar guardar cualquier registro", "priority": "alta"},
    {"text": "No se puede acceder a reportes críticos de la empresa", "priority": "alta"},
    {"text": "El sistema está caído y afecta la operación diaria", "priority": "alta"},
    {"text": "No puedo recuperar mi cuenta y tengo una entrega urgente hoy", "priority": "alta"},
    {"text": "El sistema no permite iniciar sesión a ningún usuario", "priority": "alta"},
    {"text": "El módulo de caja no abre y hay clientes esperando", "priority": "alta"},
    {"text": "Error crítico al procesar matrícula de varios estudiantes", "priority": "alta"},
    {"text": "La plataforma no responde y se detuvo la atención", "priority": "alta"},
    {"text": "Se duplicaron pagos y hay reclamos de clientes", "priority": "alta"},
    {"text": "No se puede completar ninguna transacción", "priority": "alta"},
    {"text": "El sistema bloquea la creación de pedidos urgentes", "priority": "alta"},
    {"text": "La aplicación muestra pantalla en blanco para todos los usuarios", "priority": "alta"},
    {"text": "No funciona el sistema y la operación está paralizada", "priority": "alta"},

    # Media
    {"text": "El sistema está lento desde ayer", "priority": "media"},
    {"text": "El reporte tarda mucho en generarse", "priority": "media"},
    {"text": "Algunos usuarios no reciben notificaciones", "priority": "media"},
    {"text": "El formulario guarda datos pero demora demasiado", "priority": "media"},
    {"text": "Hay errores ocasionales al cargar imágenes", "priority": "media"},
    {"text": "La tabla de productos no ordena correctamente", "priority": "media"},
    {"text": "El correo de confirmación llega con retraso", "priority": "media"},
    {"text": "El panel muestra datos desactualizados", "priority": "media"},
    {"text": "El buscador no encuentra algunos registros", "priority": "media"},
    {"text": "La página de productos demora en cargar", "priority": "media"},
    {"text": "El sistema tarda en responder al guardar cambios", "priority": "media"},
    {"text": "A veces se demora la carga del dashboard", "priority": "media"},
    {"text": "El filtro de fechas no muestra todos los resultados", "priority": "media"},
    {"text": "El reporte mensual muestra algunos datos incompletos", "priority": "media"},
    {"text": "La pantalla de usuarios se actualiza con retraso", "priority": "media"},
    {"text": "El sistema permite guardar pero demora varios segundos", "priority": "media"},
    {"text": "El módulo de categorías carga lentamente", "priority": "media"},
    {"text": "Algunos productos no aparecen en la búsqueda", "priority": "media"},
    {"text": "La validación del formulario no aparece de inmediato", "priority": "media"},
    {"text": "El correo de recuperación tarda en llegar", "priority": "media"},
    {"text": "El sistema muestra datos antiguos hasta actualizar la página", "priority": "media"},
    {"text": "El menú tarda en responder en algunas pantallas", "priority": "media"},
    {"text": "Hay retraso al cargar imágenes del catálogo", "priority": "media"},
    {"text": "Los reportes funcionan pero demoran demasiado", "priority": "media"},
    {"text": "El listado de alumnos tarda en mostrarse", "priority": "media"},
    {"text": "Algunos botones responden después de varios segundos", "priority": "media"},
    {"text": "La exportación de datos demora más de lo esperado", "priority": "media"},
    {"text": "El sistema no actualiza el stock inmediatamente", "priority": "media"},
    {"text": "La búsqueda de matrículas tarda demasiado", "priority": "media"},
    {"text": "El sistema muestra una alerta ocasional al guardar", "priority": "media"},
    {"text": "El panel administrativo carga lento en horas punta", "priority": "media"},
    {"text": "Algunos usuarios reportan lentitud en el login", "priority": "media"},
    {"text": "El historial de movimientos tarda en aparecer", "priority": "media"},
    {"text": "El sistema demora al cambiar entre módulos", "priority": "media"},
    {"text": "La vista de reportes se congela por momentos", "priority": "media"},
    {"text": "Algunos correos automáticos llegan duplicados", "priority": "media"},
    {"text": "El sistema tarda en procesar archivos grandes", "priority": "media"},
    {"text": "La página carga pero algunos datos aparecen tarde", "priority": "media"},
    {"text": "El formulario responde lento al seleccionar categoría", "priority": "media"},
    {"text": "La sección de notificaciones no se actualiza siempre", "priority": "media"},

    # Baja
    {"text": "Quiero cambiar el color del botón principal", "priority": "baja"},
    {"text": "Solicito actualizar mi foto de perfil", "priority": "baja"},
    {"text": "Necesito cambiar el texto de bienvenida", "priority": "baja"},
    {"text": "Quisiera agregar un logo en la pantalla inicial", "priority": "baja"},
    {"text": "El nombre de una categoría está mal escrito", "priority": "baja"},
    {"text": "Necesito modificar el color del menú", "priority": "baja"},
    {"text": "Quiero cambiar el orden de algunos elementos visuales", "priority": "baja"},
    {"text": "Solicito agregar una descripción más larga en mi perfil", "priority": "baja"},
    {"text": "Hay un pequeño error ortográfico en la página de ayuda", "priority": "baja"},
    {"text": "Quiero cambiar el tamaño de una imagen", "priority": "baja"},
    {"text": "Deseo modificar el color de fondo del panel", "priority": "baja"},
    {"text": "Quiero actualizar el texto del pie de página", "priority": "baja"},
    {"text": "Solicito cambiar el icono de una sección", "priority": "baja"},
    {"text": "Hay una tilde faltante en un mensaje", "priority": "baja"},
    {"text": "Quiero cambiar la posición de un botón", "priority": "baja"},
    {"text": "Deseo agregar una imagen decorativa en la portada", "priority": "baja"},
    {"text": "Quiero cambiar el nombre visible de una opción del menú", "priority": "baja"},
    {"text": "Solicito mejorar el texto de una descripción", "priority": "baja"},
    {"text": "Hay un pequeño detalle visual en una tarjeta", "priority": "baja"},
    {"text": "Quiero cambiar el color de una etiqueta", "priority": "baja"},
    {"text": "Deseo cambiar el orden de las secciones del inicio", "priority": "baja"},
    {"text": "Quiero que el botón sea un poco más grande", "priority": "baja"},
    {"text": "Hay un espacio extra entre dos textos", "priority": "baja"},
    {"text": "Solicito cambiar una palabra del mensaje de bienvenida", "priority": "baja"},
    {"text": "Quiero modificar el estilo de una tarjeta informativa", "priority": "baja"},
    {"text": "El logo debería verse un poco más centrado", "priority": "baja"},
    {"text": "Quiero cambiar una imagen de portada", "priority": "baja"},
    {"text": "Solicito ajustar el tamaño de fuente del título", "priority": "baja"},
    {"text": "Hay un texto con mayúscula incorrecta", "priority": "baja"},
    {"text": "Quiero cambiar el color de un borde", "priority": "baja"},
    {"text": "Deseo actualizar el texto de una sección informativa", "priority": "baja"},
    {"text": "Hay un detalle de alineación en el formulario", "priority": "baja"},
    {"text": "Quiero cambiar el color de los enlaces", "priority": "baja"},
    {"text": "Solicito agregar una frase corta en la pantalla inicial", "priority": "baja"},
    {"text": "Necesito corregir una palabra mal escrita", "priority": "baja"},
    {"text": "Quiero cambiar el orden de los botones del menú", "priority": "baja"},
    {"text": "Deseo reemplazar una imagen decorativa", "priority": "baja"},
    {"text": "Hay un pequeño margen que se ve diferente", "priority": "baja"},
    {"text": "Quiero actualizar el nombre de una categoría visual", "priority": "baja"},
    {"text": "Solicito cambiar el texto de un botón secundario", "priority": "baja"},
]


def main():
    os.makedirs("data", exist_ok=True)

    df = pd.DataFrame(tickets)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    df.to_csv(DATA_PATH, index=False, encoding="utf-8")

    print(f"Dataset generado en: {DATA_PATH}")
    print(f"Total de tickets: {len(df)}")
    print("\nDistribución de clases:")
    print(df["priority"].value_counts())


if __name__ == "__main__":
    main()