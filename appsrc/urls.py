"""
URL configuration for appsrc project.

The `urlpatterns` list routes URLs to views.
"""
from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path('admin/', admin.site.urls),
    # Root URL will go to core app
    path('', include('core.urls')),
]
